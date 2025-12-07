#!/usr/bin/env python3
"""
Privacy Filter Service for Road Hazard Detection

This service handles privacy protection by detecting and blurring sensitive
information in uploaded images before processing and storage.

Features:
- Face detection using Haar Cascades
- License plate detection using OCR
- Automatic Gaussian blur application
- Configurable blur intensity
- Batch processing support
"""

import logging
import io
import base64
from typing import Optional, List, Tuple, Dict, Any
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import structlog

logger = structlog.get_logger(__name__)

class PrivacyFilterService:
    """Service for privacy filtering of uploaded images"""
    
    def __init__(self, blur_kernel_size: int = 51, enable_face_detection: bool = True):
        """Initialize privacy filter service
        
        Args:
            blur_kernel_size: Size of Gaussian blur kernel (must be odd)
            enable_face_detection: Enable face detection
        """
        self.blur_kernel_size = blur_kernel_size if blur_kernel_size % 2 == 1 else blur_kernel_size + 1
        self.enable_face_detection = enable_face_detection
        
        # Initialize face detection cascade
        self.face_cascade = None
        if enable_face_detection:
            try:
                cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                self.face_cascade = cv2.CascadeClassifier(cascade_path)
                
                if self.face_cascade.empty():
                    logger.warning("Failed to load face cascade, face detection disabled")
                    self.enable_face_detection = False
                else:
                    logger.info("Face detection cascade loaded successfully")
                    
            except Exception as e:
                logger.warning(f"Failed to initialize face detection: {e}")
                self.enable_face_detection = False
        
        # Initialize OCR for license plate detection (optional)
        self.ocr_reader = None
        try:
            import easyocr
            self.ocr_reader = easyocr.Reader(['en'], gpu=False)
            logger.info("OCR reader initialized for license plate detection")
        except ImportError:
            logger.warning("EasyOCR not available, license plate detection disabled")
        except Exception as e:
            logger.warning(f"Failed to initialize OCR: {e}")
        
        logger.info(
            "Privacy filter service initialized",
            blur_kernel_size=self.blur_kernel_size,
            face_detection_enabled=self.enable_face_detection,
            ocr_available=self.ocr_reader is not None
        )
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces in an image
        
        Args:
            image: Input image as numpy array (BGR format)
            
        Returns:
            List of face bounding boxes as (x, y, w, h) tuples
        """
        if not self.enable_face_detection or self.face_cascade is None:
            return []
        
        try:
            # Convert to grayscale for face detection
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            
            return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]
            
        except Exception as e:
            logger.error(f"Face detection failed: {e}")
            return []
    
    def detect_license_plates(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect license plates using OCR
        
        Args:
            image: Input image as numpy array (BGR format)
            
        Returns:
            List of license plate bounding boxes as (x, y, w, h) tuples
        """
        if self.ocr_reader is None:
            return []
        
        try:
            # Convert BGR to RGB for OCR
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Use OCR to find text regions
            results = self.ocr_reader.readtext(image_rgb)
            
            license_plates = []
            for (bbox, text, confidence) in results:
                # Filter potential license plates based on text patterns
                if self._is_license_plate_text(text, confidence):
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
    
    def _is_license_plate_text(self, text: str, confidence: float, min_confidence: float = 0.5) -> bool:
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
        """Apply Gaussian blur to a specific region
        
        Args:
            image: Input image
            x, y, w, h: Region coordinates and dimensions
            
        Returns:
            Image with blurred region
        """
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
    
    def apply_privacy_filter(self, image: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
        """Apply privacy filter to an image
        
        Args:
            image: Input image as numpy array (BGR format)
            
        Returns:
            Tuple of (filtered_image, statistics)
        """
        result = image.copy()
        stats = {
            'faces_detected': 0,
            'faces_blurred': 0,
            'license_plates_detected': 0,
            'license_plates_blurred': 0
        }
        
        try:
            # Detect and blur faces
            if self.enable_face_detection:
                faces = self.detect_faces(image)
                stats['faces_detected'] = len(faces)
                
                for x, y, w, h in faces:
                    result = self.blur_region(result, x, y, w, h)
                    stats['faces_blurred'] += 1
            
            # Detect and blur license plates
            license_plates = self.detect_license_plates(image)
            stats['license_plates_detected'] = len(license_plates)
            
            for x, y, w, h in license_plates:
                result = self.blur_region(result, x, y, w, h)
                stats['license_plates_blurred'] += 1
            
            logger.info(
                "Privacy filter applied",
                **stats
            )
            
        except Exception as e:
            logger.error(f"Privacy filtering failed: {e}")
            # Return original image if filtering fails
            return image, {'error': str(e)}
        
        return result, stats
    
    def process_image_file(self, image_path: str) -> Tuple[np.ndarray, Dict[str, int]]:
        """Process an image file and apply privacy filter
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Tuple of (filtered_image, statistics)
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Cannot load image: {image_path}")
            
            # Apply privacy filter
            return self.apply_privacy_filter(image)
            
        except Exception as e:
            logger.error(f"Failed to process image file {image_path}: {e}")
            raise
    
    def process_image_bytes(self, image_data: bytes) -> Tuple[bytes, Dict[str, int]]:
        """Process image bytes and apply privacy filter
        
        Args:
            image_data: Raw image bytes
            
        Returns:
            Tuple of (filtered_image_bytes, statistics)
        """
        try:
            # Convert bytes to numpy array
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                raise ValueError("Cannot decode image bytes")
            
            # Apply privacy filter
            filtered_image, stats = self.apply_privacy_filter(image)
            
            # Convert back to bytes
            success, encoded_image = cv2.imencode('.jpg', filtered_image)
            if not success:
                raise ValueError("Failed to encode filtered image")
            
            filtered_bytes = encoded_image.tobytes()
            
            logger.info(
                "Image bytes processed with privacy filter",
                original_size=len(image_data),
                filtered_size=len(filtered_bytes),
                **stats
            )
            
            return filtered_bytes, stats
            
        except Exception as e:
            logger.error(f"Failed to process image bytes: {e}")
            raise
    
    def process_base64_image(self, base64_data: str) -> Tuple[str, Dict[str, int]]:
        """Process base64 encoded image and apply privacy filter
        
        Args:
            base64_data: Base64 encoded image data (with or without data URL prefix)
            
        Returns:
            Tuple of (filtered_base64_data, statistics)
        """
        try:
            # Remove data URL prefix if present
            if base64_data.startswith('data:image'):
                base64_data = base64_data.split(',')[1]
            
            # Decode base64 to bytes
            image_bytes = base64.b64decode(base64_data)
            
            # Process image bytes
            filtered_bytes, stats = self.process_image_bytes(image_bytes)
            
            # Encode back to base64
            filtered_base64 = base64.b64encode(filtered_bytes).decode('utf-8')
            
            return filtered_base64, stats
            
        except Exception as e:
            logger.error(f"Failed to process base64 image: {e}")
            raise
    
    def validate_image_safety(self, image: np.ndarray) -> Dict[str, Any]:
        """Validate image for sensitive content detection
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Dictionary with validation results
        """
        validation_result = {
            'safe': True,
            'faces_detected': 0,
            'license_plates_detected': 0,
            'recommendations': []
        }
        
        try:
            # Detect faces
            if self.enable_face_detection:
                faces = self.detect_faces(image)
                validation_result['faces_detected'] = len(faces)
                
                if len(faces) > 0:
                    validation_result['safe'] = False
                    validation_result['recommendations'].append("Apply face blur before processing")
            
            # Detect license plates
            license_plates = self.detect_license_plates(image)
            validation_result['license_plates_detected'] = len(license_plates)
            
            if len(license_plates) > 0:
                validation_result['safe'] = False
                validation_result['recommendations'].append("Apply license plate blur before processing")
            
            logger.info(
                "Image safety validation completed",
                safe=validation_result['safe'],
                **validation_result
            )
            
        except Exception as e:
            logger.error(f"Image safety validation failed: {e}")
            validation_result['error'] = str(e)
            validation_result['safe'] = False
        
        return validation_result

# Global privacy filter service instance
privacy_filter_service = PrivacyFilterService()

def get_privacy_filter_service() -> PrivacyFilterService:
    """Get the global privacy filter service instance"""
    return privacy_filter_service
