#!/usr/bin/env python3
"""
YOLOv8 Training Script for Road Hazard Detection

This script trains a YOLOv8 model to detect 5 types of road hazards:
- pothole
- speed_breaker
- stalled_vehicle
- debris
- road_damage

Target Performance:
- mAP@0.5 > 85%
- Inference time < 100ms on GPU
- Model size < 10MB after optimization
"""

import os
import sys
import yaml
import logging
import argparse
from pathlib import Path
from datetime import datetime

import torch
import numpy as np
from ultralytics import YOLO
from ultralytics.utils import LOGGER
import wandb

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class HazardDetectionTrainer:
    """YOLOv8 trainer for road hazard detection"""
    
    def __init__(self, config_path='../models/config.yaml'):
        """Initialize trainer with configuration"""
        self.config_path = config_path
        self.config = self.load_config()
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
    def load_config(self):
        """Load training configuration"""
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info(f"Loaded configuration from {self.config_path}")
            return config
        except FileNotFoundError:
            logger.warning(f"Config file not found at {self.config_path}, using defaults")
            return self.get_default_config()
    
    def get_default_config(self):
        """Get default training configuration"""
        return {
            'model': {
                'name': 'yolov8n.pt',  # YOLOv8 nano for edge devices
                'img_size': 640,
                'classes': ['pothole', 'speed_breaker', 'stalled_vehicle', 'debris', 'road_damage']
            },
            'training': {
                'epochs': 100,
                'batch_size': 16,
                'patience': 15,  # Early stopping patience
                'save_period': 10,
                'workers': 8,
                'optimizer': 'AdamW',
                'lr0': 0.01,
                'lrf': 0.1,
                'momentum': 0.937,
                'weight_decay': 0.0005,
                'warmup_epochs': 3.0,
                'warmup_momentum': 0.8,
                'warmup_bias_lr': 0.1,
                'box': 7.5,
                'cls': 0.5,
                'dfl': 1.5,
                'pose': 12.0,
                'kobj': 1.0,
                'label_smoothing': 0.0,
                'nbs': 64,
                'overlap_mask': True,
                'mask_ratio': 4,
                'dropout': 0.0,
                'val': True
            },
            'augmentation': {
                'hsv_h': 0.015,
                'hsv_s': 0.7,
                'hsv_v': 0.4,
                'degrees': 0.0,
                'translate': 0.1,
                'scale': 0.5,
                'shear': 0.0,
                'perspective': 0.0,
                'flipud': 0.0,
                'fliplr': 0.5,
                'mosaic': 1.0,
                'mixup': 0.0,
                'copy_paste': 0.0
            },
            'paths': {
                'data': '../datasets/hazard_data.yaml',
                'project': '../models/runs',
                'name': 'hazard_detection'
            }
        }
        
    def setup_data_config(self):
        """Create data configuration file for YOLO training"""
        data_config = {
            'path': '../datasets',
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': len(self.config['model']['classes']),
            'names': {i: name for i, name in enumerate(self.config['model']['classes'])}
        }
        
        data_config_path = Path(self.config['paths']['data'])
        data_config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(data_config_path, 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False)
        
        logger.info(f"Created data configuration: {data_config_path}")
        return str(data_config_path)
    
    def initialize_model(self):
        """Initialize YOLOv8 model"""
        try:
            model_name = self.config['model']['name']
            self.model = YOLO(model_name)
            logger.info(f"Initialized YOLO model: {model_name}")
            
            # Print model info
            self.model.info()
            
        except Exception as e:
            logger.error(f"Failed to initialize model: {e}")
            raise
    
    def setup_wandb(self, project_name="road-hazard-detection"):
        """Setup Weights & Biases logging"""
        try:
            wandb.init(
                project=project_name,
                config=self.config,
                name=f"yolov8_hazard_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                tags=["yolov8", "hazard-detection", "road-safety"]
            )
            logger.info("Weights & Biases initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize wandb: {e}")
    
    def train(self, use_wandb=True, resume=False):
        """Train the YOLOv8 model"""
        try:
            # Setup logging
            if use_wandb:
                self.setup_wandb()
            
            # Setup data configuration
            data_path = self.setup_data_config()
            
            # Initialize model
            if self.model is None:
                self.initialize_model()
            
            # Training parameters
            training_args = {
                'data': data_path,
                'epochs': self.config['training']['epochs'],
                'imgsz': self.config['model']['img_size'],
                'batch': self.config['training']['batch_size'],
                'patience': self.config['training']['patience'],
                'save_period': self.config['training']['save_period'],
                'workers': self.config['training']['workers'],
                'optimizer': self.config['training']['optimizer'],
                'lr0': self.config['training']['lr0'],
                'lrf': self.config['training']['lrf'],
                'momentum': self.config['training']['momentum'],
                'weight_decay': self.config['training']['weight_decay'],
                'warmup_epochs': self.config['training']['warmup_epochs'],
                'warmup_momentum': self.config['training']['warmup_momentum'],
                'warmup_bias_lr': self.config['training']['warmup_bias_lr'],
                'box': self.config['training']['box'],
                'cls': self.config['training']['cls'],
                'dfl': self.config['training']['dfl'],
                'dropout': self.config['training']['dropout'],
                'val': self.config['training']['val'],
                'project': self.config['paths']['project'],
                'name': self.config['paths']['name'],
                'exist_ok': True,
                'resume': resume,
                'device': self.device
            }
            
            # Add augmentation parameters
            for key, value in self.config['augmentation'].items():
                training_args[key] = value
            
            logger.info("Starting training...")
            logger.info(f"Training arguments: {training_args}")
            
            # Train the model
            results = self.model.train(**training_args)
            
            # Save the best model
            best_model_path = Path(self.config['paths']['project']) / self.config['paths']['name'] / 'weights' / 'best.pt'
            target_model_path = Path('../models/hazard_detector.pt')
            target_model_path.parent.mkdir(parents=True, exist_ok=True)
            
            if best_model_path.exists():
                import shutil
                shutil.copy2(best_model_path, target_model_path)
                logger.info(f"Best model saved to: {target_model_path}")
            
            # Log final metrics
            if hasattr(results, 'results_dict'):
                metrics = results.results_dict
                logger.info(f"Training completed. Final metrics: {metrics}")
                
                if use_wandb:
                    wandb.log({"final_metrics": metrics})
            
            return results
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise
        finally:
            if use_wandb:
                wandb.finish()
    
    def validate(self, model_path=None):
        """Validate the trained model"""
        try:
            if model_path is None:
                model_path = '../models/hazard_detector.pt'
            
            if not Path(model_path).exists():
                logger.error(f"Model not found: {model_path}")
                return None
            
            # Load model for validation
            model = YOLO(model_path)
            
            # Run validation
            data_path = self.setup_data_config()
            results = model.val(
                data=data_path,
                imgsz=self.config['model']['img_size'],
                batch=self.config['training']['batch_size'],
                device=self.device
            )
            
            # Extract metrics
            metrics = {
                'mAP50': results.box.map50,
                'mAP50-95': results.box.map,
                'precision': results.box.mp,
                'recall': results.box.mr,
                'f1': results.box.f1
            }
            
            logger.info(f"Validation metrics: {metrics}")
            
            # Check if target performance is met
            if metrics['mAP50'] >= 0.85:
                logger.info("✓ Target mAP@0.5 > 85% achieved!")
            else:
                logger.warning(f"✗ Target mAP@0.5 not met. Current: {metrics['mAP50']:.3f}")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            return None
    
    def export_model(self, model_path=None, formats=['onnx', 'tflite']):
        """Export model to different formats"""
        try:
            if model_path is None:
                model_path = '../models/hazard_detector.pt'
            
            if not Path(model_path).exists():
                logger.error(f"Model not found: {model_path}")
                return False
            
            model = YOLO(model_path)
            
            export_results = {}
            for format_type in formats:
                try:
                    logger.info(f"Exporting to {format_type}...")
                    result = model.export(
                        format=format_type,
                        imgsz=self.config['model']['img_size'],
                        optimize=True,
                        half=True,  # FP16 quantization
                        simplify=True
                    )
                    export_results[format_type] = result
                    logger.info(f"✓ Successfully exported to {format_type}")
                except Exception as e:
                    logger.error(f"✗ Failed to export to {format_type}: {e}")
                    export_results[format_type] = None
            
            return export_results
            
        except Exception as e:
            logger.error(f"Model export failed: {e}")
            return None


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train YOLOv8 for road hazard detection')
    parser.add_argument('--config', type=str, default='../models/config.yaml', 
                       help='Path to configuration file')
    parser.add_argument('--resume', action='store_true', help='Resume training from checkpoint')
    parser.add_argument('--no-wandb', action='store_true', help='Disable Weights & Biases logging')
    parser.add_argument('--validate-only', action='store_true', help='Only run validation')
    parser.add_argument('--export-only', action='store_true', help='Only export model')
    parser.add_argument('--model-path', type=str, help='Path to model for validation/export')
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = HazardDetectionTrainer(config_path=args.config)
    
    try:
        if args.validate_only:
            # Run validation only
            metrics = trainer.validate(model_path=args.model_path)
            if metrics:
                print("\nValidation Results:")
                for metric, value in metrics.items():
                    print(f"{metric}: {value:.4f}")
                    
        elif args.export_only:
            # Export model only
            results = trainer.export_model(model_path=args.model_path)
            if results:
                print("\nExport Results:")
                for format_type, result in results.items():
                    status = "✓ Success" if result else "✗ Failed"
                    print(f"{format_type}: {status}")
                    
        else:
            # Full training pipeline
            logger.info("Starting training pipeline...")
            
            # Train model
            results = trainer.train(use_wandb=not args.no_wandb, resume=args.resume)
            
            # Validate trained model
            logger.info("Running validation...")
            metrics = trainer.validate()
            
            # Export model
            logger.info("Exporting model...")
            export_results = trainer.export_model()
            
            logger.info("Training pipeline completed successfully!")
            
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Training pipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()