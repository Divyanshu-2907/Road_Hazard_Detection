#!/usr/bin/env python3
"""
Privacy Filter for Road Hazard Detection

This script provides automatic face and license plate detection and blurring
to protect privacy before uploading images to cloud services.

Features:
- Face detection using Haar Cascades and DNN
- License plate detection using OCR (EasyOCR)
- Gaussian blur with configurable kernel size
- Real-time processing optimization
- Batch processing support
"""

import os
import sys
import cv2
import numpy as np
import logging
from pathlib import Path
from typing import List, Tuple, Optional, Union
import argparse

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class PrivacyFilter:
    """Privacy filter for face and license plate blurring"""
    
    def __init__(self, blur_kernel_size: int = 51, face_detection_method: str = 'haar',
                 license_plate_detection: bool = True, face_detection: bool = True):
        """Initialize privacy filter
        
        Args:
            blur_kernel_size: Size of Gaussian blur kernel (must be odd)
            face_detection_method: 'haar' or 'dnn' for face detection
            license_plate_detection: Enable license plate detection
            face_detection: Enable face detection
        """
        self.blur_kernel_size = blur_kernel_size if blur_kernel_size % 2 == 1 else blur_kernel_size + 1
        self.face_detection_method = face_detection_method
        self.license_plate_detection = license_plate_detection
        self.face_detection = face_detection
        
        # Initialize face detection
        self.face_cascade = None
        self.face_net = None
        if self.face_detection:
            self.init_face_detection()
        
        # Initialize license plate detection
        self.ocr_reader = None
        if self.license_plate_detection:
            self.init_license_plate_detection()
        
        logger.info(f"Privacy filter initialized - Blur kernel: {self.blur_kernel_size}, "
                   f"Face detection: {self.face_detection} ({self.face_detection_method}), "
                   f"License plate detection: {self.license_plate_detection}")
    
    def init_face_detection(self):
        """Initialize face detection models"""
        if self.face_detection_method == 'haar':
            # Use Haar cascade for fast detection
            try:
                cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                self.face_cascade = cv2.CascadeClassifier(cascade_path)
                
                if self.face_cascade.empty():
                    raise Exception("Failed to load Haar cascade")
                
                logger.info("Haar cascade face detection initialized")
                
            except Exception as e:
                logger.error(f"Failed to initialize Haar cascade: {e}")
                self.face_detection = False
        
        elif self.face_detection_method == 'dnn':
            # Use DNN model for more accurate detection
            try:
                # Download DNN models if not present
                model_dir = Path(__file__).parent / 'models'
                model_dir.mkdir(exist_ok=True)
                
                prototxt_path = model_dir / 'opencv_face_detector.pbtxt'
                model_path = model_dir / 'opencv_face_detector_uint8.pb'
                
                # Check if models exist, if not provide download instructions
                if not (prototxt_path.exists() and model_path.exists()):
                    logger.warning("DNN face detection models not found. Download from:")
                    logger.warning("https://github.com/opencv/opencv/tree/master/samples/dnn/face_detector")
                    logger.warning("Falling back to Haar cascade")
                    self.face_detection_method = 'haar'
                    self.init_face_detection()
                    return
                
                self.face_net = cv2.dnn.readNetFromTensorflow(str(model_path), str(prototxt_path))
                logger.info("DNN face detection initialized")
                
            except Exception as e:
                logger.error(f"Failed to initialize DNN face detection: {e}")
                logger.info("Falling back to Haar cascade")
                self.face_detection_method = 'haar'
                self.init_face_detection()
    
    def init_license_plate_detection(self):
        """Initialize license plate detection using OCR"""
        try:
            import easyocr
            self.ocr_reader = easyocr.Reader(['en'], gpu=False)  # Use CPU for stability
            logger.info("EasyOCR license plate detection initialized")
            
        except ImportError:
            logger.warning("EasyOCR not available. Install with: pip install easyocr")
            self.license_plate_detection = False
        except Exception as e:
            logger.error(f"Failed to initialize OCR: {e}")
            self.license_plate_detection = False
    
    def detect_faces_haar(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using Haar cascade"""
        if self.face_cascade is None:
            return []
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]
    
    def detect_faces_dnn(self, image: np.ndarray, conf_threshold: float = 0.5) -> List[Tuple[int, int, int, int]]:
        """Detect faces using DNN model"""
        if self.face_net is None:
            return []
        
        h, w = image.shape[:2]
        
        # Create blob from image
        blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300), [104, 117, 123])
        
        # Set input to network
        self.face_net.setInput(blob)
        
        # Run forward pass
        detections = self.face_net.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > conf_threshold:
                x1 = int(detections[0, 0, i, 3] * w)
                y1 = int(detections[0, 0, i, 4] * h)
                x2 = int(detections[0, 0, i, 5] * w)
                y2 = int(detections[0, 0, i, 6] * h)
                
                # Convert to (x, y, w, h) format
                faces.append((x1, y1, x2 - x1, y2 - y1))
        
        return faces
    
    def detect_license_plates(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect license plates using OCR"""
        if self.ocr_reader is None:
            return []
        
        try:
            # Use OCR to find text regions
            results = self.ocr_reader.readtext(image)
            
            license_plates = []
            for (bbox, text, confidence) in results:
                # Filter potential license plates based on text patterns
                if self.is_license_plate_text(text, confidence):
                    # Convert bbox to (x, y, w, h)
                    x_coords = [point[0] for point in bbox]
                    y_coords = [point[1] for point in bbox]
                    
                    x = int(min(x_coords))
                    y = int(min(y_coords))
                    w = int(max(x_coords) - x)
                    h = int(max(y_coords) - y)
                    
                    # Expand the bounding box slightly
                    padding = 10
                    x = max(0, x - padding)
                    y = max(0, y - padding)
                    w = min(image.shape[1] - x, w + 2 * padding)
                    h = min(image.shape[0] - y, h + 2 * padding)
                    
                    license_plates.append((x, y, w, h))
            
            return license_plates
            
        except Exception as e:
            logger.error(f"License plate detection failed: {e}")
            return []
    
    def is_license_plate_text(self, text: str, confidence: float, min_confidence: float = 0.5) -> bool:
        """Check if detected text resembles a license plate"""
        if confidence < min_confidence:
            return False
        
        # Clean the text
        text = text.strip().upper()
        
        # Remove common OCR artifacts
        text = text.replace(' ', '').replace('-', '').replace('_', '')
        
        # Check length (typical license plates are 5-8 characters)
        if len(text) < 4 or len(text) > 10:
            return False
        
        # Check for alphanumeric characters (license plates typically contain both)
        has_letter = any(c.isalpha() for c in text)
        has_digit = any(c.isdigit() for c in text)
        
        # Should have both letters and numbers, or be mostly alphanumeric
        alphanumeric_ratio = sum(1 for c in text if c.isalnum()) / len(text)
        
        return (has_letter and has_digit) or alphanumeric_ratio > 0.8
    
    def blur_region(self, image: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
        """Apply Gaussian blur to a specific region"""
        # Ensure coordinates are within image bounds
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(image.shape[1], x + w)
        y2 = min(image.shape[0], y + h)
        
        if x2 <= x1 or y2 <= y1:
            return image
        
        # Extract region
        region = image[y1:y2, x1:x2]
        
        if region.size == 0:
            return image
        
        # Apply Gaussian blur
        blurred_region = cv2.GaussianBlur(region, (self.blur_kernel_size, self.blur_kernel_size), 0)
        
        # Replace region in original image
        result = image.copy()
        result[y1:y2, x1:x2] = blurred_region
        
        return result
    
    def blur_sensitive_areas(self, image: np.ndarray) -> np.ndarray:
        """Detect and blur faces and license plates in image"""
        result = image.copy()
        
        # Track blurred regions for statistics
        blurred_faces = 0
        blurred_plates = 0
        
        # Detect and blur faces
        if self.face_detection:
            if self.face_detection_method == 'haar':
                faces = self.detect_faces_haar(image)
            else:
                faces = self.detect_faces_dnn(image)
            
            for x, y, w, h in faces:
                result = self.blur_region(result, x, y, w, h)
                blurred_faces += 1
        
        # Detect and blur license plates
        if self.license_plate_detection:
            license_plates = self.detect_license_plates(image)
            
            for x, y, w, h in license_plates:
                result = self.blur_region(result, x, y, w, h)
                blurred_plates += 1
        
        # Log statistics occasionally
        if blurred_faces > 0 or blurred_plates > 0:
            logger.debug(f"Blurred {blurred_faces} faces and {blurred_plates} license plates")
        
        return result
    
    def process_video(self, input_path: str, output_path: str, display: bool = False) -> bool:
        """Process video file and apply privacy filter"""
        logger.info(f"Processing video: {input_path} -> {output_path}")
        
        # Open input video
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            logger.error(f"Cannot open video file: {input_path}")
            return False
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.info(f"Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")
        
        # Setup output video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        processed_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Convert BGR to RGB for processing
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Apply privacy filter
                filtered_frame_rgb = self.blur_sensitive_areas(frame_rgb)
                
                # Convert back to BGR for video writer
                filtered_frame_bgr = cv2.cvtColor(filtered_frame_rgb, cv2.COLOR_RGB2BGR)
                
                # Write frame
                out.write(filtered_frame_bgr)
                processed_count += 1
                
                # Display if requested
                if display:
                    cv2.imshow('Privacy Filtered Video', filtered_frame_bgr)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                # Log progress
                if frame_count % 100 == 0:
                    progress = frame_count / total_frames * 100
                    logger.info(f"Processed {frame_count}/{total_frames} frames ({progress:.1f}%)")
        
        except KeyboardInterrupt:
            logger.info("Processing interrupted by user")
        
        finally:
            cap.release()
            out.release()
            if display:
                cv2.destroyAllWindows()
        
        logger.info(f"Video processing completed. Processed {processed_count} frames")
        return processed_count > 0
    
    def process_image(self, input_path: str, output_path: str) -> bool:
        """Process single image and apply privacy filter"""
        logger.info(f"Processing image: {input_path} -> {output_path}")
        
        # Load image
        image = cv2.imread(input_path)
        if image is None:
            logger.error(f"Cannot load image: {input_path}")
            return False
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply privacy filter
        filtered_image_rgb = self.blur_sensitive_areas(image_rgb)
        
        # Convert back to BGR and save
        filtered_image_bgr = cv2.cvtColor(filtered_image_rgb, cv2.COLOR_RGB2BGR)
        
        success = cv2.imwrite(output_path, filtered_image_bgr)
        
        if success:
            logger.info(f"Filtered image saved: {output_path}")
        else:
            logger.error(f"Failed to save filtered image: {output_path}")
        
        return success
    
    def process_batch(self, input_dir: str, output_dir: str, extensions: List[str] = None) -> int:
        """Process batch of images"""
        if extensions is None:
            extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Find all image files
        image_files = []
        for ext in extensions:
            image_files.extend(list(input_path.glob(f'*{ext}')))
            image_files.extend(list(input_path.glob(f'*{ext.upper()}')))
        
        logger.info(f"Found {len(image_files)} images to process")
        
        processed_count = 0
        for image_file in image_files:
            try:
                output_file = output_path / image_file.name
                if self.process_image(str(image_file), str(output_file)):
                    processed_count += 1
            except Exception as e:
                logger.error(f"Failed to process {image_file}: {e}")
        
        logger.info(f"Batch processing completed. Processed {processed_count}/{len(image_files)} images")
        return processed_count


def main():
    """Main privacy filter function"""
    parser = argparse.ArgumentParser(description='Privacy filter for face and license plate blurring')
    parser.add_argument('--input', type=str, required=True,
                       help='Input file/directory path')
    parser.add_argument('--output', type=str, required=True,
                       help='Output file/directory path')
    parser.add_argument('--mode', choices=['image', 'video', 'batch'], default='image',
                       help='Processing mode')
    parser.add_argument('--blur-kernel', type=int, default=51,
                       help='Blur kernel size (must be odd)')
    parser.add_argument('--face-method', choices=['haar', 'dnn'], default='haar',
                       help='Face detection method')
    parser.add_argument('--no-faces', action='store_true',
                       help='Disable face detection')
    parser.add_argument('--no-plates', action='store_true',
                       help='Disable license plate detection')
    parser.add_argument('--display', action='store_true',
                       help='Display processed video (video mode only)')
    
    args = parser.parse_args()
    
    try:
        # Initialize privacy filter
        privacy_filter = PrivacyFilter(
            blur_kernel_size=args.blur_kernel,
            face_detection_method=args.face_method,
            license_plate_detection=not args.no_plates,
            face_detection=not args.no_faces
        )
        
        # Process based on mode
        if args.mode == 'image':
            success = privacy_filter.process_image(args.input, args.output)
            if not success:
                sys.exit(1)
                
        elif args.mode == 'video':
            success = privacy_filter.process_video(args.input, args.output, args.display)
            if not success:
                sys.exit(1)
                
        elif args.mode == 'batch':
            processed_count = privacy_filter.process_batch(args.input, args.output)
            if processed_count == 0:
                logger.error("No images were processed successfully")
                sys.exit(1)
        
        logger.info("Privacy filtering completed successfully!")
        
    except KeyboardInterrupt:
        logger.info("Privacy filtering interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Privacy filtering failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()