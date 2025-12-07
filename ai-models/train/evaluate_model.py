#!/usr/bin/env python3
"""
Model Evaluation Script for Road Hazard Detection

This script provides comprehensive evaluation metrics for the trained YOLOv8 model.
Includes precision, recall, mAP, F1-score, confusion matrix, and performance benchmarks.

Evaluation Criteria:
- mAP@0.5 > 85%
- Inference time < 100ms
- Model size < 10MB
- Memory usage < 500MB
"""

import os
import sys
import time
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime
import psutil

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from ultralytics import YOLO
import cv2
from tqdm import tqdm
import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class HazardDetectionEvaluator:
    """Comprehensive evaluator for hazard detection model"""
    
    def __init__(self, model_path, test_data_path=None):
        """Initialize evaluator"""
        self.model_path = model_path
        self.test_data_path = test_data_path or '../datasets/test'
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.class_names = ['pothole', 'speed_breaker', 'stalled_vehicle', 'debris', 'road_damage']
        self.results = {}
        
        logger.info(f"Using device: {self.device}")
        self.load_model()
    
    def load_model(self):
        """Load the trained model"""
        try:
            if not Path(self.model_path).exists():
                raise FileNotFoundError(f"Model not found: {self.model_path}")
            
            self.model = YOLO(self.model_path)
            logger.info(f"Model loaded successfully: {self.model_path}")
            
            # Get model info
            model_info = self.get_model_info()
            logger.info(f"Model info: {model_info}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def get_model_info(self):
        """Get model information"""
        model_info = {}
        
        # Model size
        model_size = Path(self.model_path).stat().st_size / (1024 * 1024)  # MB
        model_info['size_mb'] = round(model_size, 2)
        
        # Parameter count
        if hasattr(self.model.model, 'parameters'):
            param_count = sum(p.numel() for p in self.model.model.parameters())
            model_info['parameters'] = param_count
        
        # Model architecture
        model_info['architecture'] = str(self.model.model.__class__.__name__)
        
        return model_info
    
    def benchmark_inference_speed(self, num_iterations=100, image_size=(640, 640)):
        """Benchmark inference speed"""
        logger.info("Benchmarking inference speed...")
        
        # Warm up GPU
        dummy_image = np.random.randint(0, 255, (*image_size, 3), dtype=np.uint8)
        for _ in range(10):
            _ = self.model(dummy_image, verbose=False)
        
        # Benchmark
        times = []
        memory_usage = []
        
        for i in tqdm(range(num_iterations), desc="Benchmarking"):
            # Monitor memory before inference
            process = psutil.Process()
            mem_before = process.memory_info().rss / 1024 / 1024  # MB
            
            # Time inference
            start_time = time.time()
            results = self.model(dummy_image, verbose=False)
            end_time = time.time()
            
            # Monitor memory after inference
            mem_after = process.memory_info().rss / 1024 / 1024  # MB
            
            inference_time = (end_time - start_time) * 1000  # ms
            times.append(inference_time)
            memory_usage.append(max(mem_before, mem_after))
        
        # Calculate statistics
        speed_stats = {
            'mean_ms': np.mean(times),
            'std_ms': np.std(times),
            'min_ms': np.min(times),
            'max_ms': np.max(times),
            'p95_ms': np.percentile(times, 95),
            'p99_ms': np.percentile(times, 99),
            'fps': 1000 / np.mean(times),
            'memory_mb': np.mean(memory_usage)
        }
        
        logger.info(f"Inference speed stats: {speed_stats}")
        
        # Check performance targets
        if speed_stats['mean_ms'] < 100:
            logger.info("✓ Inference time target met (<100ms)")
        else:
            logger.warning(f"✗ Inference time target not met. Current: {speed_stats['mean_ms']:.2f}ms")
        
        if speed_stats['memory_mb'] < 500:
            logger.info("✓ Memory usage target met (<500MB)")
        else:
            logger.warning(f"✗ Memory usage target not met. Current: {speed_stats['memory_mb']:.2f}MB")
        
        return speed_stats
    
    def evaluate_accuracy(self, confidence_threshold=0.5):
        """Evaluate model accuracy on test dataset"""
        logger.info("Evaluating model accuracy...")
        
        # Run validation on test set
        data_config_path = self.create_test_data_config()
        
        try:
            results = self.model.val(
                data=data_config_path,
                imgsz=640,
                batch=16,
                conf=confidence_threshold,
                iou=0.6,
                device=self.device,
                plots=True,
                save_json=True
            )
            
            # Extract metrics
            accuracy_metrics = {
                'mAP50': float(results.box.map50),
                'mAP50_95': float(results.box.map),
                'precision': float(results.box.mp),
                'recall': float(results.box.mr),
                'f1_score': float(results.box.f1)
            }
            
            # Per-class metrics
            if hasattr(results.box, 'maps'):
                class_maps = results.box.maps
                for i, class_name in enumerate(self.class_names):
                    if i < len(class_maps):
                        accuracy_metrics[f'mAP50_{class_name}'] = float(class_maps[i])
            
            logger.info(f"Accuracy metrics: {accuracy_metrics}")
            
            # Check accuracy targets
            if accuracy_metrics['mAP50'] >= 0.85:
                logger.info("✓ Accuracy target met (mAP@0.5 >= 85%)")
            else:
                logger.warning(f"✗ Accuracy target not met. Current mAP@0.5: {accuracy_metrics['mAP50']:.3f}")
            
            return accuracy_metrics
            
        except Exception as e:
            logger.error(f"Accuracy evaluation failed: {e}")
            return None
    
    def create_test_data_config(self):
        """Create data configuration for testing"""
        data_config = {
            'path': str(Path(self.test_data_path).parent.absolute()),
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': len(self.class_names),
            'names': {i: name for i, name in enumerate(self.class_names)}
        }
        
        config_path = Path(self.test_data_path).parent / 'test_config.yaml'
        
        import yaml
        with open(config_path, 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False)
        
        return str(config_path)
    
    def analyze_class_distribution(self):
        """Analyze class distribution in test set"""
        logger.info("Analyzing class distribution...")
        
        test_labels_dir = Path(self.test_data_path) / 'labels'
        if not test_labels_dir.exists():
            logger.warning("Test labels directory not found")
            return None
        
        class_counts = {name: 0 for name in self.class_names}
        total_annotations = 0
        
        for label_file in test_labels_dir.glob('*.txt'):
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        class_id = int(parts[0])
                        if 0 <= class_id < len(self.class_names):
                            class_counts[self.class_names[class_id]] += 1
                            total_annotations += 1
        
        # Calculate percentages
        class_distribution = {}
        for class_name, count in class_counts.items():
            percentage = (count / total_annotations * 100) if total_annotations > 0 else 0
            class_distribution[class_name] = {
                'count': count,
                'percentage': round(percentage, 2)
            }
        
        logger.info(f"Class distribution: {class_distribution}")
        return class_distribution
    
    def generate_confusion_matrix(self, predictions, ground_truth):
        """Generate confusion matrix"""
        logger.info("Generating confusion matrix...")
        
        try:
            # Create confusion matrix
            cm = confusion_matrix(ground_truth, predictions, labels=range(len(self.class_names)))
            
            # Plot confusion matrix
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=self.class_names,
                       yticklabels=self.class_names)
            plt.title('Confusion Matrix - Road Hazard Detection')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            
            # Save plot
            output_dir = Path('../models/evaluation')
            output_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info("Confusion matrix saved")
            return cm
            
        except Exception as e:
            logger.error(f"Failed to generate confusion matrix: {e}")
            return None
    
    def generate_classification_report(self, predictions, ground_truth):
        """Generate detailed classification report"""
        logger.info("Generating classification report...")
        
        try:
            report = classification_report(
                ground_truth, predictions,
                target_names=self.class_names,
                output_dict=True,
                zero_division=0
            )
            
            # Convert to DataFrame for better formatting
            df_report = pd.DataFrame(report).transpose()
            
            # Save report
            output_dir = Path('../models/evaluation')
            output_dir.mkdir(parents=True, exist_ok=True)
            df_report.to_csv(output_dir / 'classification_report.csv')
            
            logger.info("Classification report saved")
            return report
            
        except Exception as e:
            logger.error(f"Failed to generate classification report: {e}")
            return None
    
    def create_performance_plots(self, metrics):
        """Create performance visualization plots"""
        logger.info("Creating performance plots...")
        
        try:
            output_dir = Path('../models/evaluation')
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Plot 1: Overall metrics
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # mAP scores
            map_metrics = ['mAP50', 'mAP50_95']
            map_values = [metrics.get(m, 0) for m in map_metrics]
            ax1.bar(map_metrics, map_values, color=['skyblue', 'lightcoral'])
            ax1.set_ylabel('Score')
            ax1.set_title('Mean Average Precision')
            ax1.set_ylim(0, 1)
            for i, v in enumerate(map_values):
                ax1.text(i, v + 0.01, f'{v:.3f}', ha='center')
            
            # Precision, Recall, F1
            prf_metrics = ['precision', 'recall', 'f1_score']
            prf_values = [metrics.get(m, 0) for m in prf_metrics]
            ax2.bar(prf_metrics, prf_values, color=['lightgreen', 'orange', 'purple'])
            ax2.set_ylabel('Score')
            ax2.set_title('Precision, Recall, F1-Score')
            ax2.set_ylim(0, 1)
            for i, v in enumerate(prf_values):
                ax2.text(i, v + 0.01, f'{v:.3f}', ha='center')
            
            # Per-class mAP (if available)
            class_maps = []
            class_names_available = []
            for class_name in self.class_names:
                key = f'mAP50_{class_name}'
                if key in metrics:
                    class_maps.append(metrics[key])
                    class_names_available.append(class_name)
            
            if class_maps:
                ax3.bar(class_names_available, class_maps, color='lightblue')
                ax3.set_ylabel('mAP@0.5')
                ax3.set_title('Per-Class Performance')
                ax3.tick_params(axis='x', rotation=45)
                for i, v in enumerate(class_maps):
                    ax3.text(i, v + 0.01, f'{v:.3f}', ha='center')
            
            # Performance targets
            targets = ['mAP@0.5', 'Inference Time', 'Model Size', 'Memory Usage']
            current = [
                metrics.get('mAP50', 0),
                min(1.0, 100 / metrics.get('mean_inference_ms', 100)),  # Normalized
                min(1.0, 10 / metrics.get('model_size_mb', 10)),  # Normalized
                min(1.0, 500 / metrics.get('memory_mb', 500))  # Normalized
            ]
            target_values = [0.85, 1.0, 1.0, 1.0]
            
            x = np.arange(len(targets))
            width = 0.35
            
            ax4.bar(x - width/2, current, width, label='Current', color='lightcoral')
            ax4.bar(x + width/2, target_values, width, label='Target', color='lightgreen')
            ax4.set_ylabel('Normalized Score')
            ax4.set_title('Performance vs Targets')
            ax4.set_xticks(x)
            ax4.set_xticklabels(targets, rotation=45)
            ax4.legend()
            ax4.set_ylim(0, 1.2)
            
            plt.tight_layout()
            plt.savefig(output_dir / 'performance_metrics.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info("Performance plots saved")
            
        except Exception as e:
            logger.error(f"Failed to create performance plots: {e}")
    
    def run_comprehensive_evaluation(self):
        """Run comprehensive evaluation pipeline"""
        logger.info("Starting comprehensive evaluation...")
        
        try:
            evaluation_results = {}
            
            # 1. Model information
            model_info = self.get_model_info()
            evaluation_results['model_info'] = model_info
            
            # 2. Inference speed benchmark
            speed_stats = self.benchmark_inference_speed()
            evaluation_results['performance'] = speed_stats
            
            # 3. Accuracy evaluation
            accuracy_metrics = self.evaluate_accuracy()
            if accuracy_metrics:
                evaluation_results['accuracy'] = accuracy_metrics
            
            # 4. Class distribution analysis
            class_distribution = self.analyze_class_distribution()
            if class_distribution:
                evaluation_results['class_distribution'] = class_distribution
            
            # 5. Combine all metrics for plotting
            combined_metrics = {**accuracy_metrics, **speed_stats, **model_info}
            
            # 6. Create visualization plots
            self.create_performance_plots(combined_metrics)
            
            # 7. Save complete evaluation report
            self.save_evaluation_report(evaluation_results)
            
            # 8. Print summary
            self.print_evaluation_summary(evaluation_results)
            
            return evaluation_results
            
        except Exception as e:
            logger.error(f"Comprehensive evaluation failed: {e}")
            return None
    
    def save_evaluation_report(self, results):
        """Save evaluation report to JSON"""
        output_dir = Path('../models/evaluation')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        report_path = output_dir / f'evaluation_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        
        with open(report_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"Evaluation report saved: {report_path}")
    
    def print_evaluation_summary(self, results):
        """Print evaluation summary"""
        print("\n" + "="*80)
        print("ROAD HAZARD DETECTION MODEL - EVALUATION SUMMARY")
        print("="*80)
        
        # Model Info
        if 'model_info' in results:
            model_info = results['model_info']
            print(f"\n📊 MODEL INFORMATION:")
            print(f"   Size: {model_info.get('size_mb', 'N/A')} MB")
            print(f"   Parameters: {model_info.get('parameters', 'N/A'):,}")
            print(f"   Architecture: {model_info.get('architecture', 'N/A')}")
        
        # Performance
        if 'performance' in results:
            perf = results['performance']
            print(f"\n⚡ PERFORMANCE METRICS:")
            print(f"   Average Inference Time: {perf.get('mean_ms', 0):.2f} ms")
            print(f"   95th Percentile: {perf.get('p95_ms', 0):.2f} ms")
            print(f"   FPS: {perf.get('fps', 0):.1f}")
            print(f"   Memory Usage: {perf.get('memory_mb', 0):.1f} MB")
        
        # Accuracy
        if 'accuracy' in results:
            acc = results['accuracy']
            print(f"\n🎯 ACCURACY METRICS:")
            print(f"   mAP@0.5: {acc.get('mAP50', 0):.3f}")
            print(f"   mAP@0.5:0.95: {acc.get('mAP50_95', 0):.3f}")
            print(f"   Precision: {acc.get('precision', 0):.3f}")
            print(f"   Recall: {acc.get('recall', 0):.3f}")
            print(f"   F1-Score: {acc.get('f1_score', 0):.3f}")
        
        # Target Assessment
        print(f"\n✅ TARGET ASSESSMENT:")
        
        targets_met = 0
        total_targets = 4
        
        if 'accuracy' in results and results['accuracy'].get('mAP50', 0) >= 0.85:
            print(f"   ✓ Accuracy Target: PASSED (mAP@0.5 >= 85%)")
            targets_met += 1
        else:
            print(f"   ✗ Accuracy Target: FAILED (mAP@0.5 < 85%)")
        
        if 'performance' in results and results['performance'].get('mean_ms', 0) < 100:
            print(f"   ✓ Speed Target: PASSED (Inference < 100ms)")
            targets_met += 1
        else:
            print(f"   ✗ Speed Target: FAILED (Inference >= 100ms)")
        
        if 'model_info' in results and results['model_info'].get('size_mb', 0) < 10:
            print(f"   ✓ Size Target: PASSED (Model < 10MB)")
            targets_met += 1
        else:
            print(f"   ✗ Size Target: FAILED (Model >= 10MB)")
        
        if 'performance' in results and results['performance'].get('memory_mb', 0) < 500:
            print(f"   ✓ Memory Target: PASSED (Memory < 500MB)")
            targets_met += 1
        else:
            print(f"   ✗ Memory Target: FAILED (Memory >= 500MB)")
        
        print(f"\n🏆 OVERALL SCORE: {targets_met}/{total_targets} targets met")
        
        if targets_met == total_targets:
            print("   🎉 ALL TARGETS ACHIEVED! Model ready for deployment.")
        elif targets_met >= 3:
            print("   👍 Most targets achieved. Minor optimization needed.")
        else:
            print("   ⚠️  Multiple targets missed. Significant optimization required.")
        
        print("="*80)


def main():
    """Main evaluation function"""
    parser = argparse.ArgumentParser(description='Evaluate YOLOv8 hazard detection model')
    parser.add_argument('--model', type=str, default='../models/hazard_detector.pt',
                       help='Path to trained model')
    parser.add_argument('--test-data', type=str, default='../datasets/test',
                       help='Path to test dataset')
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='Confidence threshold for detection')
    parser.add_argument('--iterations', type=int, default=100,
                       help='Number of iterations for speed benchmark')
    
    args = parser.parse_args()
    
    try:
        # Initialize evaluator
        evaluator = HazardDetectionEvaluator(args.model, args.test_data)
        
        # Run comprehensive evaluation
        results = evaluator.run_comprehensive_evaluation()
        
        if results:
            logger.info("Evaluation completed successfully!")
        else:
            logger.error("Evaluation failed!")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()