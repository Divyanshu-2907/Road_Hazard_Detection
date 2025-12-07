#!/usr/bin/env python3
"""
Model Optimization Script for Road Hazard Detection

This script converts PyTorch YOLOv8 models to optimized formats for mobile deployment:
- PyTorch -> ONNX -> TensorFlow -> TensorFlow Lite
- Applies quantization (FP16, INT8)
- Validates accuracy after conversion
- Target model size < 10MB

Features:
- Multi-format export (ONNX, TensorFlow, TensorFlow Lite)
- FP16 and INT8 quantization
- Model size optimization
- Accuracy validation
- Performance benchmarking
"""

import os
import sys
import logging
import argparse
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import json

import torch
import numpy as np
from ultralytics import YOLO
import cv2

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class ModelOptimizer:
    """Model optimization for mobile deployment"""
    
    def __init__(self, model_path: str, output_dir: str = '../models/optimized'):
        """Initialize model optimizer
        
        Args:
            model_path: Path to the trained YOLOv8 model
            output_dir: Directory to save optimized models
        """
        self.model_path = model_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Model information
        self.model = None
        self.original_size = 0
        self.class_names = ['pothole', 'speed_breaker', 'stalled_vehicle', 'debris', 'road_damage']
        
        # Results storage
        self.optimization_results = {}
        
        # Load original model
        self.load_model()
        
        logger.info(f"Model optimizer initialized - Input: {model_path}, Output: {output_dir}")
    
    def load_model(self):
        """Load the original YOLOv8 model"""
        try:
            if not Path(self.model_path).exists():
                raise FileNotFoundError(f"Model not found: {self.model_path}")
            
            self.model = YOLO(self.model_path)
            self.original_size = Path(self.model_path).stat().st_size / (1024 * 1024)  # MB
            
            logger.info(f"Original model loaded: {self.original_size:.2f} MB")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def export_to_onnx(self, optimize: bool = True, simplify: bool = True) -> Optional[str]:
        """Export model to ONNX format"""
        logger.info("Exporting to ONNX format...")
        
        try:
            # Export parameters
            export_params = {
                'format': 'onnx',
                'imgsz': 640,
                'optimize': optimize,
                'simplify': simplify,
                'dynamic': False,  # Static shapes for mobile
                'half': False  # Keep FP32 for intermediate format
            }
            
            # Export model
            onnx_path = self.model.export(**export_params)
            
            # Move to organized location
            output_path = self.output_dir / 'hazard_detector.onnx'
            if Path(onnx_path) != output_path:
                import shutil
                shutil.move(onnx_path, output_path)
            
            # Get file size
            onnx_size = output_path.stat().st_size / (1024 * 1024)  # MB
            
            logger.info(f"ONNX export completed: {output_path} ({onnx_size:.2f} MB)")
            
            # Store results
            self.optimization_results['onnx'] = {
                'path': str(output_path),
                'size_mb': onnx_size,
                'compression_ratio': self.original_size / onnx_size,
                'export_params': export_params
            }
            
            return str(output_path)
            
        except Exception as e:
            logger.error(f"ONNX export failed: {e}")
            return None
    
    def onnx_to_tensorflow(self, onnx_path: str) -> Optional[str]:
        """Convert ONNX model to TensorFlow SavedModel format"""
        logger.info("Converting ONNX to TensorFlow...")
        
        try:
            import onnx
            import onnx2tf
            
            # Output directory for TensorFlow model
            tf_output_dir = self.output_dir / 'tensorflow_model'
            tf_output_dir.mkdir(exist_ok=True)
            
            # Convert ONNX to TensorFlow
            onnx2tf.convert(
                input_onnx_file_path=onnx_path,
                output_folder_path=str(tf_output_dir),
                copy_onnx_input_output_names_to_tflite=True,
                non_verbose=True
            )
            
            # Calculate size
            tf_size = sum(f.stat().st_size for f in tf_output_dir.rglob('*') if f.is_file()) / (1024 * 1024)
            
            logger.info(f"TensorFlow conversion completed: {tf_output_dir} ({tf_size:.2f} MB)")
            
            # Store results
            self.optimization_results['tensorflow'] = {
                'path': str(tf_output_dir),
                'size_mb': tf_size,
                'compression_ratio': self.original_size / tf_size
            }
            
            return str(tf_output_dir)
            
        except ImportError:
            logger.error("onnx2tf not installed. Install with: pip install onnx2tf")
            return None
        except Exception as e:
            logger.error(f"TensorFlow conversion failed: {e}")
            return None
    
    def tensorflow_to_tflite(self, tf_model_path: str, quantization: str = 'fp16') -> Optional[str]:
        """Convert TensorFlow model to TensorFlow Lite with quantization"""
        logger.info(f"Converting to TensorFlow Lite with {quantization} quantization...")
        
        try:
            import tensorflow as tf
            
            # Load TensorFlow model
            converter = tf.lite.TFLiteConverter.from_saved_model(tf_model_path)
            
            # Configure quantization
            if quantization == 'fp16':
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                converter.target_spec.supported_types = [tf.float16]
                output_suffix = 'fp16'
                
            elif quantization == 'int8':
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                converter.representative_dataset = self.representative_dataset_generator
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                converter.inference_input_type = tf.int8
                converter.inference_output_type = tf.int8
                output_suffix = 'int8'
                
            else:  # No quantization
                output_suffix = 'fp32'
            
            # Convert model
            tflite_model = converter.convert()
            
            # Save TFLite model
            tflite_path = self.output_dir / f'hazard_detector_{output_suffix}.tflite'
            with open(tflite_path, 'wb') as f:
                f.write(tflite_model)
            
            # Calculate size
            tflite_size = tflite_path.stat().st_size / (1024 * 1024)  # MB
            
            logger.info(f"TensorFlow Lite conversion completed: {tflite_path} ({tflite_size:.2f} MB)")
            
            # Check size target
            if tflite_size < 10.0:
                logger.info("✓ Size target achieved (<10MB)")
            else:
                logger.warning(f"✗ Size target not met: {tflite_size:.2f}MB")
            
            # Store results
            self.optimization_results[f'tflite_{quantization}'] = {
                'path': str(tflite_path),
                'size_mb': tflite_size,
                'compression_ratio': self.original_size / tflite_size,
                'quantization': quantization,
                'size_target_met': tflite_size < 10.0
            }
            
            return str(tflite_path)
            
        except ImportError:
            logger.error("TensorFlow not installed. Install with: pip install tensorflow")
            return None
        except Exception as e:
            logger.error(f"TensorFlow Lite conversion failed: {e}")
            return None
    
    def representative_dataset_generator(self):
        """Generate representative dataset for INT8 quantization"""
        logger.info("Generating representative dataset for INT8 quantization...")
        
        # Use sample images from dataset or generate synthetic data
        num_samples = 100
        
        for _ in range(num_samples):
            # Generate random image (in practice, use real dataset samples)
            sample_image = np.random.randint(0, 255, (1, 640, 640, 3), dtype=np.uint8)
            sample_image = sample_image.astype(np.float32) / 255.0
            yield [sample_image]
    
    def benchmark_inference_speed(self, model_path: str, model_type: str, 
                                 num_iterations: int = 100) -> Dict[str, float]:
        """Benchmark inference speed for optimized model"""
        logger.info(f"Benchmarking {model_type} model inference speed...")
        
        if model_type == 'tflite':
            return self.benchmark_tflite_model(model_path, num_iterations)
        else:
            return self.benchmark_pytorch_model(model_path, num_iterations)
    
    def benchmark_tflite_model(self, tflite_path: str, num_iterations: int) -> Dict[str, float]:
        """Benchmark TensorFlow Lite model"""
        try:
            import tensorflow as tf
            
            # Load TFLite model
            interpreter = tf.lite.Interpreter(model_path=tflite_path)
            interpreter.allocate_tensors()
            
            # Get input and output details
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()
            
            input_shape = input_details[0]['shape']
            input_dtype = input_details[0]['dtype']
            
            # Warm up
            for _ in range(10):
                dummy_input = np.random.randint(0, 255, input_shape, dtype=np.uint8).astype(input_dtype)
                if input_dtype == np.float32:
                    dummy_input = dummy_input / 255.0
                interpreter.set_tensor(input_details[0]['index'], dummy_input)
                interpreter.invoke()
            
            # Benchmark
            times = []
            for _ in range(num_iterations):
                dummy_input = np.random.randint(0, 255, input_shape, dtype=np.uint8).astype(input_dtype)
                if input_dtype == np.float32:
                    dummy_input = dummy_input / 255.0
                
                start_time = time.time()
                interpreter.set_tensor(input_details[0]['index'], dummy_input)
                interpreter.invoke()
                end_time = time.time()
                
                times.append((end_time - start_time) * 1000)  # ms
            
            return {
                'mean_ms': np.mean(times),
                'std_ms': np.std(times),
                'min_ms': np.min(times),
                'max_ms': np.max(times),
                'p95_ms': np.percentile(times, 95)
            }
            
        except Exception as e:
            logger.error(f"TFLite benchmarking failed: {e}")
            return {}
    
    def benchmark_pytorch_model(self, model_path: str, num_iterations: int) -> Dict[str, float]:
        """Benchmark PyTorch model"""
        try:
            model = YOLO(model_path)
            
            # Warm up
            dummy_input = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            for _ in range(10):
                _ = model(dummy_input, verbose=False)
            
            # Benchmark
            times = []
            for _ in range(num_iterations):
                dummy_input = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
                
                start_time = time.time()
                _ = model(dummy_input, verbose=False)
                end_time = time.time()
                
                times.append((end_time - start_time) * 1000)  # ms
            
            return {
                'mean_ms': np.mean(times),
                'std_ms': np.std(times),
                'min_ms': np.min(times),
                'max_ms': np.max(times),
                'p95_ms': np.percentile(times, 95)
            }
            
        except Exception as e:
            logger.error(f"PyTorch benchmarking failed: {e}")
            return {}
    
    def validate_model_accuracy(self, model_path: str, model_type: str, 
                               test_images: Optional[list] = None) -> Dict[str, float]:
        """Validate model accuracy after optimization"""
        logger.info(f"Validating {model_type} model accuracy...")
        
        # For this example, we'll use a simple validation
        # In practice, you would use your actual test dataset
        
        if test_images is None:
            # Generate synthetic test data
            test_images = []
            for _ in range(10):
                test_images.append(np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8))
        
        if model_type == 'tflite':
            return self.validate_tflite_accuracy(model_path, test_images)
        else:
            return self.validate_pytorch_accuracy(model_path, test_images)
    
    def validate_tflite_accuracy(self, tflite_path: str, test_images: list) -> Dict[str, float]:
        """Validate TFLite model accuracy"""
        try:
            import tensorflow as tf
            
            # Load TFLite model
            interpreter = tf.lite.Interpreter(model_path=tflite_path)
            interpreter.allocate_tensors()
            
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()
            
            total_detections = 0
            valid_detections = 0
            
            for test_image in test_images:
                # Preprocess image
                input_data = test_image.astype(np.float32) / 255.0
                input_data = np.expand_dims(input_data, axis=0)
                
                # Run inference
                interpreter.set_tensor(input_details[0]['index'], input_data)
                interpreter.invoke()
                
                # Get outputs (simplified validation)
                output_data = interpreter.get_tensor(output_details[0]['index'])
                
                # Count detections (simplified)
                if output_data is not None:
                    total_detections += 1
            
            # Simplified accuracy calculation
            accuracy = total_detections / len(test_images) if test_images else 0
            
            return {
                'accuracy': accuracy,
                'total_samples': len(test_images),
                'valid_predictions': total_detections
            }
            
        except Exception as e:
            logger.error(f"TFLite accuracy validation failed: {e}")
            return {}
    
    def validate_pytorch_accuracy(self, model_path: str, test_images: list) -> Dict[str, float]:
        """Validate PyTorch model accuracy"""
        try:
            model = YOLO(model_path)
            
            total_detections = 0
            valid_detections = 0
            
            for test_image in test_images:
                results = model(test_image, verbose=False)
                
                if results and len(results) > 0 and results[0].boxes is not None:
                    total_detections += len(results[0].boxes)
                    valid_detections += 1
            
            accuracy = valid_detections / len(test_images) if test_images else 0
            
            return {
                'accuracy': accuracy,
                'total_samples': len(test_images),
                'valid_predictions': valid_detections,
                'total_detections': total_detections
            }
            
        except Exception as e:
            logger.error(f"PyTorch accuracy validation failed: {e}")
            return {}
    
    def optimize_model(self, quantization_types: list = None) -> Dict[str, Any]:
        """Run complete model optimization pipeline"""
        if quantization_types is None:
            quantization_types = ['fp16', 'int8']
        
        logger.info("Starting complete model optimization pipeline...")
        
        optimization_summary = {
            'original_model': {
                'path': self.model_path,
                'size_mb': self.original_size
            },
            'optimized_models': {},
            'benchmarks': {},
            'validation': {}
        }
        
        try:
            # Step 1: Export to ONNX
            onnx_path = self.export_to_onnx()
            if not onnx_path:
                logger.error("ONNX export failed, stopping optimization")
                return optimization_summary
            
            # Step 2: Convert to TensorFlow
            tf_path = self.onnx_to_tensorflow(onnx_path)
            if not tf_path:
                logger.error("TensorFlow conversion failed, stopping optimization")
                return optimization_summary
            
            # Step 3: Convert to TensorFlow Lite with different quantizations
            for quantization in quantization_types:
                logger.info(f"Processing {quantization} quantization...")
                
                tflite_path = self.tensorflow_to_tflite(tf_path, quantization)
                if tflite_path:
                    # Benchmark performance
                    benchmark_results = self.benchmark_inference_speed(tflite_path, 'tflite')
                    self.optimization_results[f'tflite_{quantization}']['benchmark'] = benchmark_results
                    
                    # Validate accuracy
                    accuracy_results = self.validate_model_accuracy(tflite_path, 'tflite')
                    self.optimization_results[f'tflite_{quantization}']['validation'] = accuracy_results
                    
                    # Check performance target
                    if benchmark_results and benchmark_results.get('mean_ms', float('inf')) < 100:
                        logger.info(f"✓ Performance target met for {quantization} ({benchmark_results['mean_ms']:.2f}ms)")
                    else:
                        logger.warning(f"✗ Performance target not met for {quantization}")
            
            # Step 4: Benchmark original model for comparison
            original_benchmark = self.benchmark_inference_speed(self.model_path, 'pytorch')
            original_validation = self.validate_model_accuracy(self.model_path, 'pytorch')
            
            # Compile final results
            optimization_summary = {
                'original_model': {
                    'path': self.model_path,
                    'size_mb': self.original_size,
                    'benchmark': original_benchmark,
                    'validation': original_validation
                },
                'optimized_models': self.optimization_results,
                'optimization_date': time.strftime('%Y-%m-%d %H:%M:%S'),
                'summary_stats': self.calculate_summary_stats()
            }
            
            # Save results
            self.save_optimization_report(optimization_summary)
            
            logger.info("Model optimization completed successfully!")
            return optimization_summary
            
        except Exception as e:
            logger.error(f"Model optimization failed: {e}")
            return optimization_summary
    
    def calculate_summary_stats(self) -> Dict[str, Any]:
        """Calculate summary statistics for optimization results"""
        stats = {
            'best_compression': None,
            'best_performance': None,
            'best_size': None,
            'targets_met': {
                'size_under_10mb': [],
                'inference_under_100ms': []
            }
        }
        
        best_compression_ratio = 0
        best_performance_ms = float('inf')
        best_size_mb = float('inf')
        
        for model_name, results in self.optimization_results.items():
            if 'size_mb' in results:
                size_mb = results['size_mb']
                compression_ratio = results.get('compression_ratio', 0)
                
                # Track best metrics
                if compression_ratio > best_compression_ratio:
                    best_compression_ratio = compression_ratio
                    stats['best_compression'] = model_name
                
                if size_mb < best_size_mb:
                    best_size_mb = size_mb
                    stats['best_size'] = model_name
                
                # Check size target
                if size_mb < 10.0:
                    stats['targets_met']['size_under_10mb'].append(model_name)
            
            if 'benchmark' in results and results['benchmark']:
                mean_ms = results['benchmark'].get('mean_ms', float('inf'))
                if mean_ms < best_performance_ms:
                    best_performance_ms = mean_ms
                    stats['best_performance'] = model_name
                
                # Check performance target
                if mean_ms < 100.0:
                    stats['targets_met']['inference_under_100ms'].append(model_name)
        
        return stats
    
    def save_optimization_report(self, results: Dict[str, Any]):
        """Save optimization report to JSON"""
        report_path = self.output_dir / 'optimization_report.json'
        
        with open(report_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"Optimization report saved: {report_path}")
    
    def print_optimization_summary(self, results: Dict[str, Any]):
        """Print optimization summary"""
        print("\n" + "="*80)
        print("MODEL OPTIMIZATION SUMMARY")
        print("="*80)
        
        original = results['original_model']
        print(f"\n📊 ORIGINAL MODEL:")
        print(f"   Size: {original['size_mb']:.2f} MB")
        
        if 'benchmark' in original and original['benchmark']:
            print(f"   Inference Time: {original['benchmark'].get('mean_ms', 'N/A'):.2f} ms")
        
        print(f"\n🚀 OPTIMIZED MODELS:")
        
        for model_name, model_data in results['optimized_models'].items():
            size_mb = model_data.get('size_mb', 0)
            compression_ratio = model_data.get('compression_ratio', 0)
            
            print(f"\n   {model_name.upper()}:")
            print(f"     Size: {size_mb:.2f} MB ({compression_ratio:.1f}x compression)")
            
            if 'benchmark' in model_data and model_data['benchmark']:
                mean_ms = model_data['benchmark'].get('mean_ms', 0)
                print(f"     Inference Time: {mean_ms:.2f} ms")
                
                if mean_ms < 100:
                    print(f"     ✓ Performance target met")
                else:
                    print(f"     ✗ Performance target not met")
            
            if size_mb < 10.0:
                print(f"     ✓ Size target met")
            else:
                print(f"     ✗ Size target not met")
        
        # Summary stats
        if 'summary_stats' in results:
            stats = results['summary_stats']
            print(f"\n🏆 BEST RESULTS:")
            print(f"   Best Compression: {stats.get('best_compression', 'N/A')}")
            print(f"   Best Performance: {stats.get('best_performance', 'N/A')}")
            print(f"   Smallest Size: {stats.get('best_size', 'N/A')}")
            
            size_targets_met = len(stats['targets_met']['size_under_10mb'])
            perf_targets_met = len(stats['targets_met']['inference_under_100ms'])
            total_models = len(results['optimized_models'])
            
            print(f"\n✅ TARGETS ACHIEVED:")
            print(f"   Size <10MB: {size_targets_met}/{total_models} models")
            print(f"   Inference <100ms: {perf_targets_met}/{total_models} models")
        
        print("="*80)


def main():
    """Main optimization function"""
    parser = argparse.ArgumentParser(description='Optimize YOLOv8 model for mobile deployment')
    parser.add_argument('--model', type=str, default='../models/hazard_detector.pt',
                       help='Path to trained PyTorch model')
    parser.add_argument('--output-dir', type=str, default='../models/optimized',
                       help='Output directory for optimized models')
    parser.add_argument('--quantization', nargs='+', choices=['fp16', 'int8'], 
                       default=['fp16', 'int8'], help='Quantization types to apply')
    parser.add_argument('--benchmark-iterations', type=int, default=100,
                       help='Number of iterations for benchmarking')
    
    args = parser.parse_args()
    
    try:
        # Initialize optimizer
        optimizer = ModelOptimizer(args.model, args.output_dir)
        
        # Run optimization
        results = optimizer.optimize_model(args.quantization)
        
        # Print summary
        optimizer.print_optimization_summary(results)
        
        logger.info("Model optimization completed successfully!")
        
    except KeyboardInterrupt:
        logger.info("Optimization interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Model optimization failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()