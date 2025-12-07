#!/usr/bin/env python3
"""
Data Augmentation and Preprocessing Script for Road Hazard Detection

This script handles data augmentation, preprocessing, and dataset preparation
for training the YOLOv8 hazard detection model.

Features:
- Image augmentation using Albumentations
- YOLO format annotation handling
- Dataset validation and statistics
- Train/Val/Test split generation
- Data quality checks
"""

import os
import sys
import json
import logging
import argparse
import random
import shutil
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Dict, Any

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import yaml
from tqdm import tqdm
import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class HazardDataAugmentor:
    """Data augmentation and preprocessing for hazard detection"""
    
    def __init__(self, input_dir, output_dir, image_size=(640, 640)):
        """Initialize augmentor"""
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.image_size = image_size
        self.class_names = ['pothole', 'speed_breaker', 'stalled_vehicle', 'debris', 'road_damage']
        
        # Create output directories
        self.setup_output_directories()
        
        # Initialize augmentation pipelines
        self.train_transform = self.get_train_augmentation()
        self.val_transform = self.get_validation_augmentation()
        
        # Statistics
        self.stats = {
            'original_images': 0,
            'augmented_images': 0,
            'total_annotations': 0,
            'class_distribution': {name: 0 for name in self.class_names}
        }
    
    def setup_output_directories(self):
        """Create output directory structure"""
        for split in ['train', 'val', 'test']:
            for subdir in ['images', 'labels']:
                (self.output_dir / split / subdir).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Output directories created: {self.output_dir}")
    
    def get_train_augmentation(self):
        """Get training augmentation pipeline"""
        return A.Compose([
            # Geometric transformations
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.2,
                rotate_limit=15,
                border_mode=cv2.BORDER_CONSTANT,
                value=0,
                p=0.7
            ),
            A.Perspective(scale=(0.05, 0.1), p=0.3),
            
            # Color augmentations
            A.RandomBrightnessContrast(
                brightness_limit=0.3,
                contrast_limit=0.3,
                p=0.7
            ),
            A.HueSaturationValue(
                hue_shift_limit=20,
                sat_shift_limit=30,
                val_shift_limit=20,
                p=0.7
            ),
            A.RGBShift(r_shift_limit=25, g_shift_limit=25, b_shift_limit=25, p=0.5),
            A.RandomGamma(gamma_limit=(80, 120), p=0.5),
            
            # Weather and lighting effects
            A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.3, p=0.2),
            A.RandomRain(
                slant_lower=-10, slant_upper=10,
                drop_length=15, drop_width=1,
                drop_color=(200, 200, 200),
                blur_value=7,
                brightness_coefficient=0.7,
                rain_type='heavy',  # can be 'drizzle', 'heavy', 'torrential'
                p=0.15
            ),
            A.RandomSunFlare(
                flare_roi=(0, 0, 1, 0.5),
                angle_lower=0,
                angle_upper=1,
                num_flare_circles_lower=6,
                num_flare_circles_upper=10,
                src_radius=400,
                src_color=(255, 255, 255),
                p=0.1
            ),
            
            # Noise and blur
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.MotionBlur(blur_limit=7, p=0.2),
            A.GaussianBlur(blur_limit=7, p=0.2),
            
            # Final resize and normalization
            A.Resize(height=self.image_size[1], width=self.image_size[0]),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ], bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels'],
            min_area=0,
            min_visibility=0.1
        ))
    
    def get_validation_augmentation(self):
        """Get validation augmentation pipeline (minimal)"""
        return A.Compose([
            A.Resize(height=self.image_size[1], width=self.image_size[0]),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ], bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels'],
            min_area=0,
            min_visibility=0.1
        ))
    
    def load_yolo_annotations(self, annotation_path: Path) -> List[Dict]:
        """Load YOLO format annotations"""
        annotations = []
        
        if annotation_path.exists():
            with open(annotation_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        annotations.append({
                            'class_id': class_id,
                            'bbox': [x_center, y_center, width, height]
                        })
        
        return annotations
    
    def save_yolo_annotations(self, annotations: List[Dict], output_path: Path):
        """Save annotations in YOLO format"""
        with open(output_path, 'w') as f:
            for ann in annotations:
                bbox = ann['bbox']
                f.write(f"{ann['class_id']} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")
    
    def augment_image_and_annotations(self, image_path: Path, augment_count: int = 3, 
                                    use_train_aug: bool = True) -> List[Tuple[np.ndarray, List[Dict]]]:
        """Augment single image with annotations"""
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            logger.error(f"Failed to load image: {image_path}")
            return []
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load annotations
        annotation_path = image_path.parent.parent / 'labels' / f"{image_path.stem}.txt"
        annotations = self.load_yolo_annotations(annotation_path)
        
        # Prepare bboxes and class labels for albumentations
        bboxes = []
        class_labels = []
        
        for ann in annotations:
            bboxes.append(ann['bbox'])
            class_labels.append(ann['class_id'])
        
        # Choose augmentation pipeline
        transform = self.train_transform if use_train_aug else self.val_transform
        
        augmented_data = []
        
        # Generate augmented versions
        for i in range(augment_count):
            try:
                # Apply augmentation
                transformed = transform(image=image, bboxes=bboxes, class_labels=class_labels)
                
                # Extract results
                aug_image = transformed['image']
                aug_bboxes = transformed['bboxes']
                aug_class_labels = transformed['class_labels']
                
                # Convert back to annotation format
                aug_annotations = []
                for bbox, class_id in zip(aug_bboxes, aug_class_labels):
                    aug_annotations.append({
                        'class_id': class_id,
                        'bbox': list(bbox)
                    })
                
                # Convert normalized image back to uint8
                if aug_image.dtype == np.float32 or aug_image.dtype == np.float64:
                    # Denormalize
                    mean = np.array([0.485, 0.456, 0.406])
                    std = np.array([0.229, 0.224, 0.225])
                    aug_image = aug_image * std + mean
                    aug_image = (aug_image * 255).astype(np.uint8)
                
                augmented_data.append((aug_image, aug_annotations))
                
            except Exception as e:
                logger.warning(f"Augmentation failed for {image_path}: {e}")
                continue
        
        return augmented_data
    
    def process_dataset(self, train_ratio: float = 0.7, val_ratio: float = 0.2, 
                       test_ratio: float = 0.1, augment_factor: int = 3):
        """Process entire dataset with augmentation and splitting"""
        logger.info("Starting dataset processing...")
        
        # Find all images
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(list(self.input_dir.glob(f"**/*{ext}")))
            image_files.extend(list(self.input_dir.glob(f"**/*{ext.upper()}")))
        
        logger.info(f"Found {len(image_files)} images")
        
        if len(image_files) == 0:
            logger.error("No images found in input directory")
            return False
        
        # Shuffle images for random split
        random.shuffle(image_files)
        
        # Calculate split indices
        total_images = len(image_files)
        train_end = int(total_images * train_ratio)
        val_end = train_end + int(total_images * val_ratio)
        
        train_images = image_files[:train_end]
        val_images = image_files[train_end:val_end]
        test_images = image_files[val_end:]
        
        logger.info(f"Dataset split: Train={len(train_images)}, Val={len(val_images)}, Test={len(test_images)}")
        
        # Process each split
        splits = [
            ('train', train_images, True, augment_factor),
            ('val', val_images, False, 1),
            ('test', test_images, False, 1)
        ]
        
        for split_name, images, use_augmentation, aug_count in splits:
            logger.info(f"Processing {split_name} split...")
            
            output_img_dir = self.output_dir / split_name / 'images'
            output_label_dir = self.output_dir / split_name / 'labels'
            
            for idx, image_path in enumerate(tqdm(images, desc=f"Processing {split_name}")):
                try:
                    # Generate augmented data
                    augmented_data = self.augment_image_and_annotations(
                        image_path, aug_count, use_augmentation
                    )
                    
                    if not augmented_data:
                        continue
                    
                    # Save augmented images and annotations
                    for aug_idx, (aug_image, aug_annotations) in enumerate(augmented_data):
                        # Generate output filename
                        if aug_count > 1:
                            output_name = f"{image_path.stem}_aug{aug_idx}"
                        else:
                            output_name = image_path.stem
                        
                        # Save image
                        output_image_path = output_img_dir / f"{output_name}.jpg"
                        aug_image_bgr = cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR)
                        cv2.imwrite(str(output_image_path), aug_image_bgr)
                        
                        # Save annotations
                        output_label_path = output_label_dir / f"{output_name}.txt"
                        self.save_yolo_annotations(aug_annotations, output_label_path)
                        
                        # Update statistics
                        self.stats['augmented_images'] += 1
                        self.stats['total_annotations'] += len(aug_annotations)
                        
                        for ann in aug_annotations:
                            class_id = ann['class_id']
                            if 0 <= class_id < len(self.class_names):
                                self.stats['class_distribution'][self.class_names[class_id]] += 1
                    
                    self.stats['original_images'] += 1
                    
                except Exception as e:
                    logger.error(f"Failed to process {image_path}: {e}")
                    continue
        
        # Generate dataset configuration
        self.create_dataset_config()
        
        # Generate statistics report
        self.generate_statistics_report()
        
        logger.info("Dataset processing completed successfully!")
        return True
    
    def create_dataset_config(self):
        """Create YOLO dataset configuration file"""
        config = {
            'path': str(self.output_dir.absolute()),
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': len(self.class_names),
            'names': {i: name for i, name in enumerate(self.class_names)}
        }
        
        config_path = self.output_dir / 'hazard_data.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        logger.info(f"Dataset configuration saved: {config_path}")
    
    def generate_statistics_report(self):
        """Generate dataset statistics report"""
        logger.info("Generating statistics report...")
        
        # Create statistics directory
        stats_dir = self.output_dir / 'statistics'
        stats_dir.mkdir(exist_ok=True)
        
        # Save statistics to JSON
        stats_path = stats_dir / 'dataset_stats.json'
        with open(stats_path, 'w') as f:
            json.dump(self.stats, f, indent=2)
        
        # Create visualization plots
        self.create_statistics_plots(stats_dir)
        
        # Print summary
        self.print_statistics_summary()
    
    def create_statistics_plots(self, output_dir: Path):
        """Create statistics visualization plots"""
        try:
            # Plot 1: Class distribution
            classes = list(self.stats['class_distribution'].keys())
            counts = list(self.stats['class_distribution'].values())
            
            plt.figure(figsize=(12, 8))
            
            # Class distribution bar plot
            plt.subplot(2, 2, 1)
            bars = plt.bar(classes, counts, color='skyblue', edgecolor='navy', alpha=0.7)
            plt.title('Class Distribution', fontsize=14, fontweight='bold')
            plt.xlabel('Hazard Types')
            plt.ylabel('Number of Annotations')
            plt.xticks(rotation=45)
            
            # Add value labels on bars
            for bar, count in zip(bars, counts):
                plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                        str(count), ha='center', va='bottom')
            
            # Class distribution pie chart
            plt.subplot(2, 2, 2)
            colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99', '#ff99cc']
            plt.pie(counts, labels=classes, colors=colors, autopct='%1.1f%%', startangle=90)
            plt.title('Class Distribution (%)', fontsize=14, fontweight='bold')
            
            # Dataset split visualization
            plt.subplot(2, 2, 3)
            split_counts = self.get_split_counts()
            split_names = list(split_counts.keys())
            split_values = list(split_counts.values())
            
            plt.bar(split_names, split_values, color=['lightcoral', 'lightgreen', 'lightblue'])
            plt.title('Dataset Split', fontsize=14, fontweight='bold')
            plt.xlabel('Split')
            plt.ylabel('Number of Images')
            
            for i, v in enumerate(split_values):
                plt.text(i, v + 10, str(v), ha='center', va='bottom')
            
            # Summary statistics
            plt.subplot(2, 2, 4)
            plt.axis('off')
            
            summary_text = f"""
Dataset Summary:
• Original Images: {self.stats['original_images']:,}
• Augmented Images: {self.stats['augmented_images']:,}
• Total Annotations: {self.stats['total_annotations']:,}
• Classes: {len(self.class_names)}
• Avg. Annotations/Image: {self.stats['total_annotations']/max(1, self.stats['augmented_images']):.1f}
            """
            
            plt.text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
            plt.title('Summary Statistics', fontsize=14, fontweight='bold')
            
            plt.tight_layout()
            plt.savefig(output_dir / 'dataset_statistics.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info("Statistics plots saved")
            
        except Exception as e:
            logger.error(f"Failed to create statistics plots: {e}")
    
    def get_split_counts(self):
        """Get image counts for each split"""
        split_counts = {}
        
        for split in ['train', 'val', 'test']:
            img_dir = self.output_dir / split / 'images'
            if img_dir.exists():
                image_count = len(list(img_dir.glob('*.jpg'))) + len(list(img_dir.glob('*.png')))
                split_counts[split] = image_count
            else:
                split_counts[split] = 0
        
        return split_counts
    
    def print_statistics_summary(self):
        """Print dataset statistics summary"""
        print("\n" + "="*60)
        print("DATASET STATISTICS SUMMARY")
        print("="*60)
        
        print(f"\n📊 DATASET OVERVIEW:")
        print(f"   Original Images: {self.stats['original_images']:,}")
        print(f"   Augmented Images: {self.stats['augmented_images']:,}")
        print(f"   Total Annotations: {self.stats['total_annotations']:,}")
        print(f"   Classes: {len(self.class_names)}")
        
        avg_annotations = self.stats['total_annotations'] / max(1, self.stats['augmented_images'])
        print(f"   Avg. Annotations per Image: {avg_annotations:.1f}")
        
        print(f"\n🎯 CLASS DISTRIBUTION:")
        total_annotations = sum(self.stats['class_distribution'].values())
        for class_name, count in self.stats['class_distribution'].items():
            percentage = (count / total_annotations * 100) if total_annotations > 0 else 0
            print(f"   {class_name:<20}: {count:>6} ({percentage:>5.1f}%)")
        
        print(f"\n📁 DATASET SPLITS:")
        split_counts = self.get_split_counts()
        total_images = sum(split_counts.values())
        
        for split_name, count in split_counts.items():
            percentage = (count / total_images * 100) if total_images > 0 else 0
            print(f"   {split_name.capitalize():<10}: {count:>6} images ({percentage:>5.1f}%)")
        
        print("="*60)
    
    def validate_dataset(self):
        """Validate processed dataset"""
        logger.info("Validating processed dataset...")
        
        validation_results = {
            'valid': True,
            'issues': [],
            'warnings': []
        }
        
        for split in ['train', 'val', 'test']:
            img_dir = self.output_dir / split / 'images'
            label_dir = self.output_dir / split / 'labels'
            
            if not img_dir.exists():
                validation_results['issues'].append(f"Missing image directory: {img_dir}")
                validation_results['valid'] = False
                continue
            
            if not label_dir.exists():
                validation_results['issues'].append(f"Missing label directory: {label_dir}")
                validation_results['valid'] = False
                continue
            
            # Check image-annotation pairs
            image_files = list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png'))
            
            for image_file in image_files:
                label_file = label_dir / f"{image_file.stem}.txt"
                
                if not label_file.exists():
                    validation_results['warnings'].append(f"Missing annotation: {label_file}")
                else:
                    # Validate annotation format
                    try:
                        annotations = self.load_yolo_annotations(label_file)
                        for ann in annotations:
                            bbox = ann['bbox']
                            if not (0 <= bbox[0] <= 1 and 0 <= bbox[1] <= 1 and 
                                   0 < bbox[2] <= 1 and 0 < bbox[3] <= 1):
                                validation_results['issues'].append(
                                    f"Invalid bbox coordinates in {label_file}: {bbox}"
                                )
                                validation_results['valid'] = False
                    except Exception as e:
                        validation_results['issues'].append(f"Invalid annotation format in {label_file}: {e}")
                        validation_results['valid'] = False
        
        # Print validation results
        if validation_results['valid']:
            logger.info("✓ Dataset validation passed")
        else:
            logger.error("✗ Dataset validation failed")
            for issue in validation_results['issues']:
                logger.error(f"  - {issue}")
        
        if validation_results['warnings']:
            logger.warning("Dataset validation warnings:")
            for warning in validation_results['warnings']:
                logger.warning(f"  - {warning}")
        
        return validation_results


def main():
    """Main data augmentation function"""
    parser = argparse.ArgumentParser(description='Data augmentation for road hazard detection')
    parser.add_argument('--input-dir', type=str, required=True,
                       help='Input directory containing images and labels')
    parser.add_argument('--output-dir', type=str, required=True,
                       help='Output directory for processed dataset')
    parser.add_argument('--image-size', type=int, nargs=2, default=[640, 640],
                       help='Target image size (width height)')
    parser.add_argument('--train-ratio', type=float, default=0.7,
                       help='Training set ratio')
    parser.add_argument('--val-ratio', type=float, default=0.2,
                       help='Validation set ratio')
    parser.add_argument('--test-ratio', type=float, default=0.1,
                       help='Test set ratio')
    parser.add_argument('--augment-factor', type=int, default=3,
                       help='Number of augmented versions per training image')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--validate-only', action='store_true',
                       help='Only validate existing dataset')
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    # Validate ratios
    if abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) > 1e-6:
        logger.error("Train, validation, and test ratios must sum to 1.0")
        sys.exit(1)
    
    try:
        # Initialize augmentor
        augmentor = HazardDataAugmentor(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            image_size=tuple(args.image_size)
        )
        
        if args.validate_only:
            # Only validate existing dataset
            validation_results = augmentor.validate_dataset()
            if not validation_results['valid']:
                sys.exit(1)
        else:
            # Process dataset
            success = augmentor.process_dataset(
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                augment_factor=args.augment_factor
            )
            
            if success:
                # Validate processed dataset
                augmentor.validate_dataset()
                logger.info("Data augmentation completed successfully!")
            else:
                logger.error("Data augmentation failed!")
                sys.exit(1)
                
    except KeyboardInterrupt:
        logger.info("Data augmentation interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Data augmentation failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()