#!/usr/bin/env python3
"""
Real-time Hazard Detection Script

This script processes video frames at 5 FPS to detect road hazards in real-time.
Returns bounding boxes with confidence scores in JSON format.

Features:
- YOLOv8 model inference
- Real-time video processing
- JSON output format
- Confidence filtering
- FPS control
- Privacy filtering integration
"""

import os
import sys
import json
import time
import logging
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO
import torch
from collections import deque

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class HazardDetector:
    """Real-time hazard detection system"""
    
    def __init__(self, model_path: str, confidence_threshold: float = 0.5, 
                 target_fps: float = 5.0, privacy_filter: bool = True):
        """Initialize hazard detector"""
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.target_fps = target_fps
        self.privacy_filter = privacy_filter
        
        # Class names
        self.class_names = ['pothole', 'speed_breaker', 'stalled_vehicle', 'debris', 'road_damage']
        
        # Performance tracking
        self.frame_times = deque(maxlen=30)  # Last 30 frames for FPS calculation
        self.detection_count = 0
        self.total_inference_time = 0.0
        
        # Device configuration
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Load model
        self.model = None
        self.load_model()
        
        # Initialize privacy filter if needed
        self.privacy_processor = None
        if self.privacy_filter:
            try:
                from privacy_filter import PrivacyFilter
                self.privacy_processor = PrivacyFilter()
                logger.info("Privacy filter initialized")
            except ImportError:
                logger.warning("Privacy filter not available")
                self.privacy_filter = False
    
    def load_model(self):
        """Load YOLOv8 model"""
        try:
            if not Path(self.model_path).exists():
                raise FileNotFoundError(f"Model not found: {self.model_path}")
            
            self.model = YOLO(self.model_path)
            self.model.to(self.device)
            
            # Warm up model
            dummy_input = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            _ = self.model(dummy_input, verbose=False)
            
            logger.info(f"Model loaded successfully: {self.model_path}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Preprocess frame for inference"""
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Apply privacy filter if enabled
        if self.privacy_filter and self.privacy_processor:
            frame_rgb = self.privacy_processor.blur_sensitive_areas(frame_rgb)
        
        return frame_rgb
    
    def detect_hazards(self, frame: np.ndarray) -> Dict[str, Any]:
        """Detect hazards in a single frame"""
        start_time = time.time()
        
        # Preprocess frame
        processed_frame = self.preprocess_frame(frame)
        
        # Run inference
        results = self.model(processed_frame, verbose=False, conf=self.confidence_threshold)
        
        # Calculate inference time
        inference_time = (time.time() - start_time) * 1000  # ms
        self.total_inference_time += inference_time
        self.detection_count += 1
        
        # Parse results
        detections = self.parse_results(results[0], frame.shape)
        
        # Create output dictionary
        output = {
            'timestamp': datetime.now().isoformat(),
            'frame_shape': frame.shape[:2],  # [height, width]
            'inference_time_ms': round(inference_time, 2),
            'detections': detections,
            'detection_count': len(detections)
        }
        
        return output
    
    def parse_results(self, result, frame_shape: Tuple[int, int, int]) -> List[Dict[str, Any]]:
        """Parse YOLO results into structured format"""
        detections = []
        
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            
            frame_height, frame_width = frame_shape[:2]
            
            for i, (box, conf, class_id) in enumerate(zip(boxes, confidences, class_ids)):
                if conf >= self.confidence_threshold and 0 <= class_id < len(self.class_names):
                    x1, y1, x2, y2 = box
                    
                    # Convert to normalized coordinates
                    x_center = (x1 + x2) / 2 / frame_width
                    y_center = (y1 + y2) / 2 / frame_height
                    width = (x2 - x1) / frame_width
                    height = (y2 - y1) / frame_height
                    
                    detection = {
                        'id': i,
                        'class': self.class_names[class_id],
                        'class_id': int(class_id),
                        'confidence': round(float(conf), 3),
                        'bbox': {
                            'x_center': round(x_center, 4),
                            'y_center': round(y_center, 4),
                            'width': round(width, 4),
                            'height': round(height, 4)
                        },
                        'bbox_pixel': {
                            'x1': int(x1),
                            'y1': int(y1),
                            'x2': int(x2),
                            'y2': int(y2)
                        },
                        'area_pixel': int((x2 - x1) * (y2 - y1)),
                        'severity': self.estimate_severity(self.class_names[class_id], conf, width * height)
                    }
                    
                    detections.append(detection)
        
        return detections
    
    def estimate_severity(self, hazard_class: str, confidence: float, normalized_area: float) -> str:
        """Estimate hazard severity based on class, confidence, and size"""
        # Base severity on confidence and size
        if confidence < 0.6:
            base_severity = 0.3
        elif confidence < 0.8:
            base_severity = 0.6
        else:
            base_severity = 0.9
        
        # Adjust based on size
        if normalized_area < 0.01:  # Small
            size_factor = 0.5
        elif normalized_area < 0.05:  # Medium
            size_factor = 0.75
        else:  # Large
            size_factor = 1.0
        
        # Class-specific adjustments
        class_multipliers = {
            'pothole': 1.0,
            'speed_breaker': 0.8,  # Generally less dangerous
            'stalled_vehicle': 1.2,  # More dangerous
            'debris': 1.1,
            'road_damage': 0.9
        }
        
        final_score = base_severity * size_factor * class_multipliers.get(hazard_class, 1.0)
        
        if final_score < 0.4:
            return 'low'
        elif final_score < 0.7:
            return 'medium'
        else:
            return 'high'
    
    def process_video_stream(self, source: str, output_file: Optional[str] = None,
                           display: bool = False, save_video: bool = False) -> None:
        """Process video stream for hazard detection"""
        logger.info(f"Starting video processing: {source}")
        
        # Open video source
        if source.isdigit():
            cap = cv2.VideoCapture(int(source))
        else:
            cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video source: {source}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.info(f"Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")
        
        # Setup output writer if saving video
        out_writer = None
        if save_video:
            output_video_path = output_file.replace('.json', '_annotated.mp4') if output_file else 'output_annotated.mp4'
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out_writer = cv2.VideoWriter(output_video_path, fourcc, self.target_fps, (width, height))
        
        # Setup frame rate control
        frame_interval = 1.0 / self.target_fps
        last_process_time = 0
        
        # Results storage
        all_results = []
        frame_count = 0
        processed_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                current_time = time.time()
                
                # Control processing frame rate
                if current_time - last_process_time >= frame_interval:
                    # Process frame
                    result = self.detect_hazards(frame)
                    result['frame_number'] = frame_count
                    all_results.append(result)
                    
                    # Draw detections if displaying or saving
                    if display or save_video:
                        annotated_frame = self.draw_detections(frame, result['detections'])
                        
                        if display:
                            cv2.imshow('Hazard Detection', annotated_frame)
                            if cv2.waitKey(1) & 0xFF == ord('q'):
                                break
                        
                        if save_video and out_writer:
                            out_writer.write(annotated_frame)
                    
                    processed_count += 1
                    last_process_time = current_time
                    
                    # Log progress
                    if processed_count % 30 == 0:  # Every 30 processed frames
                        avg_inference_time = self.total_inference_time / self.detection_count
                        logger.info(f"Processed {processed_count} frames, avg inference time: {avg_inference_time:.2f}ms")
        
        except KeyboardInterrupt:
            logger.info("Processing interrupted by user")
        
        finally:
            cap.release()
            if out_writer:
                out_writer.release()
            if display:
                cv2.destroyAllWindows()
        
        # Save results to JSON
        if output_file:
            self.save_results(all_results, output_file)
        
        # Print summary
        self.print_processing_summary(processed_count, frame_count)
        
        return all_results
    
    def draw_detections(self, frame: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        """Draw detection bounding boxes on frame"""
        annotated_frame = frame.copy()
        
        # Color map for different classes
        color_map = {
            'pothole': (0, 0, 255),        # Red
            'speed_breaker': (0, 255, 0),  # Green
            'stalled_vehicle': (255, 0, 0), # Blue
            'debris': (0, 255, 255),       # Yellow
            'road_damage': (255, 0, 255)   # Magenta
        }
        
        for detection in detections:
            bbox = detection['bbox_pixel']
            class_name = detection['class']
            confidence = detection['confidence']
            severity = detection['severity']
            
            x1, y1, x2, y2 = bbox['x1'], bbox['y1'], bbox['x2'], bbox['y2']
            color = color_map.get(class_name, (128, 128, 128))
            
            # Draw bounding box
            thickness = 3 if severity == 'high' else 2
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f} ({severity})"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            
            # Background for label
            cv2.rectangle(annotated_frame, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            
            # Label text
            cv2.putText(annotated_frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Add frame info
        info_text = f"Detections: {len(detections)} | FPS: {self.get_current_fps():.1f}"
        cv2.putText(annotated_frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return annotated_frame
    
    def get_current_fps(self) -> float:
        """Calculate current processing FPS"""
        if len(self.frame_times) < 2:
            return 0.0
        
        time_diff = self.frame_times[-1] - self.frame_times[0]
        return (len(self.frame_times) - 1) / time_diff if time_diff > 0 else 0.0
    
    def save_results(self, results: List[Dict[str, Any]], output_file: str):
        """Save detection results to JSON file"""
        # Add summary statistics
        summary = {
            'total_frames_processed': len(results),
            'total_detections': sum(len(r['detections']) for r in results),
            'average_inference_time_ms': self.total_inference_time / max(1, self.detection_count),
            'processing_date': datetime.now().isoformat(),
            'model_path': self.model_path,
            'confidence_threshold': self.confidence_threshold,
            'target_fps': self.target_fps,
            'class_names': self.class_names
        }
        
        # Count detections by class
        class_counts = {name: 0 for name in self.class_names}
        severity_counts = {'low': 0, 'medium': 0, 'high': 0}
        
        for result in results:
            for detection in result['detections']:
                class_counts[detection['class']] += 1
                severity_counts[detection['severity']] += 1
        
        summary['detections_by_class'] = class_counts
        summary['detections_by_severity'] = severity_counts
        
        # Create final output
        output_data = {
            'summary': summary,
            'results': results
        }
        
        # Save to JSON
        with open(output_file, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        logger.info(f"Results saved to: {output_file}")
    
    def print_processing_summary(self, processed_frames: int, total_frames: int):
        """Print processing summary"""
        print("\n" + "="*60)
        print("HAZARD DETECTION SUMMARY")
        print("="*60)
        
        avg_inference_time = self.total_inference_time / max(1, self.detection_count)
        processing_ratio = processed_frames / max(1, total_frames)
        
        print(f"📊 PROCESSING STATISTICS:")
        print(f"   Total Frames: {total_frames:,}")
        print(f"   Processed Frames: {processed_frames:,} ({processing_ratio:.1%})")
        print(f"   Target FPS: {self.target_fps}")
        print(f"   Average Inference Time: {avg_inference_time:.2f} ms")
        
        if avg_inference_time < 100:
            print(f"   ✓ Performance Target Met (<100ms)")
        else:
            print(f"   ✗ Performance Target Not Met (>100ms)")
        
        print("="*60)


def main():
    """Main detection function"""
    parser = argparse.ArgumentParser(description='Real-time road hazard detection')
    parser.add_argument('--model', type=str, default='../models/hazard_detector.pt',
                       help='Path to trained model')
    parser.add_argument('--source', type=str, default='0',
                       help='Video source (webcam index, video file, or RTSP stream)')
    parser.add_argument('--output', type=str, help='Output JSON file path')
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='Confidence threshold for detection')
    parser.add_argument('--fps', type=float, default=5.0,
                       help='Target processing FPS')
    parser.add_argument('--display', action='store_true',
                       help='Display annotated video')
    parser.add_argument('--save-video', action='store_true',
                       help='Save annotated video')
    parser.add_argument('--no-privacy', action='store_true',
                       help='Disable privacy filtering')
    
    args = parser.parse_args()
    
    try:
        # Initialize detector
        detector = HazardDetector(
            model_path=args.model,
            confidence_threshold=args.confidence,
            target_fps=args.fps,
            privacy_filter=not args.no_privacy
        )
        
        # Process video
        results = detector.process_video_stream(
            source=args.source,
            output_file=args.output,
            display=args.display,
            save_video=args.save_video
        )
        
        logger.info("Hazard detection completed successfully!")
        
    except KeyboardInterrupt:
        logger.info("Detection interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Detection failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()