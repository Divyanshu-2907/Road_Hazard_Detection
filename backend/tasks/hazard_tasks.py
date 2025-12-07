#!/usr/bin/env python3
"""
Hazard Processing Tasks

This module contains Celery tasks for hazard detection, processing,
and deduplication. Handles AI model inference, image processing,
and hazard database operations.

Features:
- AI model inference for hazard detection
- Image processing and privacy filtering
- Hazard deduplication
- Spatial clustering
- Background hazard processing
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path

from celery import current_task
import structlog

from tasks.celery_app import celery_app, BaseTask
from core.config import get_settings
from services.privacy_filter import get_privacy_filter_service
from services.deduplication import get_deduplication_service
from services.geospatial import get_geospatial_service
from websocket.server import broadcast_hazard_alert

logger = structlog.get_logger(__name__)

@celery_app.task(bind=True, base=BaseTask)
def process_hazard_image(self, image_data: bytes, latitude: float, longitude: float, 
                        user_id: int, confidence_threshold: float = 0.5):
    """Process uploaded hazard image with AI detection
    
    Args:
        image_data: Raw image bytes
        latitude: Hazard location latitude
        longitude: Hazard location longitude
        user_id: User ID who uploaded the image
        confidence_threshold: Minimum confidence for detection
        
    Returns:
        Dictionary with detection results
    """
    try:
        settings = get_settings()
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "privacy_filter"})
        
        # Apply privacy filter
        privacy_service = get_privacy_filter_service()
        filtered_image, privacy_stats = privacy_service.process_image_bytes(image_data)
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "ai_detection"})
        
        # Run AI detection (this would integrate with the AI model)
        detection_results = run_hazard_detection(filtered_image, confidence_threshold)
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "deduplication"})
        
        # Check for duplicates
        deduplication_service = get_deduplication_service()
        
        # Process each detection
        processed_hazards = []
        for detection in detection_results.get("detections", []):
            # Check if this is a duplicate
            duplicate_check = asyncio.run(
                deduplication_service.check_duplicate(
                    latitude, longitude, detection["hazard_type"]
                )
            )
            
            if not duplicate_check.is_duplicate:
                # New hazard, save to database
                hazard_data = {
                    "hazard_type": detection["hazard_type"],
                    "severity": detection["severity"],
                    "latitude": latitude,
                    "longitude": longitude,
                    "confidence_score": detection["confidence"],
                    "detected_by": user_id,
                    "image_url": None,  # Would be set after image upload
                    "verification_count": 1,
                    "status": "active"
                }
                
                # Save to database (this would be implemented with actual DB calls)
                saved_hazard = save_hazard_to_database(hazard_data)
                
                if saved_hazard:
                    processed_hazards.append(saved_hazard)
                    
                    # Broadcast alert to nearby users
                    asyncio.run(broadcast_hazard_alert(saved_hazard))
            else:
                # Duplicate found, increment verification
                asyncio.run(
                    deduplication_service.increment_verification(
                        duplicate_check.existing_hazard_id
                    )
                )
                
                processed_hazards.append({
                    "duplicate": True,
                    "existing_hazard_id": duplicate_check.existing_hazard_id,
                    "distance_meters": duplicate_check.distance_meters,
                    "verification_count": duplicate_check.verification_count
                })
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "completed"})
        
        result = {
            "success": True,
            "detections": detection_results,
            "processed_hazards": processed_hazards,
            "privacy_stats": privacy_stats,
            "processing_time": datetime.utcnow().isoformat()
        }
        
        logger.info(
            "Hazard image processing completed",
            user_id=user_id,
            latitude=latitude,
            longitude=longitude,
            detection_count=len(detection_results.get("detections", [])),
            new_hazards=len([h for h in processed_hazards if not h.get("duplicate")])
        )
        
        return result
        
    except Exception as e:
        logger.error(
            f"Hazard image processing failed: {e}",
            user_id=user_id,
            latitude=latitude,
            longitude=longitude
        )
        raise

@celery_app.task(bind=True, base=BaseTask)
def batch_process_hazards(self, hazard_ids: List[int]):
    """Batch process multiple hazards for analytics and updates
    
    Args:
        hazard_ids: List of hazard IDs to process
        
    Returns:
        Dictionary with processing results
    """
    try:
        processed_count = 0
        failed_count = 0
        
        for i, hazard_id in enumerate(hazard_ids):
            try:
                # Update progress
                progress = int((i / len(hazard_ids)) * 100)
                self.update_state(
                    state="PROCESSING", 
                    meta={"progress": progress, "current_hazard": hazard_id}
                )
                
                # Process individual hazard
                result = process_single_hazard(hazard_id)
                if result:
                    processed_count += 1
                else:
                    failed_count += 1
                    
            except Exception as e:
                logger.error(f"Failed to process hazard {hazard_id}: {e}")
                failed_count += 1
        
        result = {
            "success": True,
            "processed_count": processed_count,
            "failed_count": failed_count,
            "total_count": len(hazard_ids)
        }
        
        logger.info(
            "Batch hazard processing completed",
            **result
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Batch hazard processing failed: {e}")
        raise

@celery_app.task(bind=True, base=BaseTask)
def update_hazard_severity(self, hazard_id: int, new_severity: str, user_id: int):
    """Update hazard severity based on user feedback
    
    Args:
        hazard_id: Hazard ID to update
        new_severity: New severity level
        user_id: User ID making the update
        
    Returns:
        Dictionary with update result
    """
    try:
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "validation"})
        
        # Validate severity
        valid_severities = ["low", "medium", "high"]
        if new_severity not in valid_severities:
            raise ValueError(f"Invalid severity: {new_severity}")
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "database_update"})
        
        # Update hazard in database (this would be implemented with actual DB calls)
        success = update_hazard_severity_in_db(hazard_id, new_severity, user_id)
        
        if success:
            # Get updated hazard data
            hazard_data = get_hazard_from_db(hazard_id)
            
            # Broadcast update to nearby users
            if hazard_data:
                asyncio.run(broadcast_hazard_alert(hazard_data))
        
        result = {
            "success": success,
            "hazard_id": hazard_id,
            "new_severity": new_severity,
            "updated_by": user_id,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        logger.info(
            "Hazard severity updated",
            **result
        )
        
        return result
        
    except Exception as e:
        logger.error(
            f"Hazard severity update failed: {e}",
            hazard_id=hazard_id,
            new_severity=new_severity,
            user_id=user_id
        )
        raise

@celery_app.task(bind=True, base=BaseTask)
def cluster_nearby_hazards(self, cluster_radius_meters: float = 100.0):
    """Cluster nearby hazards to identify high-density areas
    
    Args:
        cluster_radius_meters: Radius for clustering in meters
        
    Returns:
        Dictionary with clustering results
    """
    try:
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "fetching_hazards"})
        
        # Get all active hazards
        geospatial_service = get_geospatial_service()
        deduplication_service = get_deduplication_service()
        
        # This would get all active hazards from database
        active_hazards = get_all_active_hazards_from_db()
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "clustering"})
        
        # Perform clustering
        from services.geospatial import LocationPoint
        
        locations = [
            LocationPoint(hazard["latitude"], hazard["longitude"])
            for hazard in active_hazards
        ]
        
        clusters = asyncio.run(
            geospatial_service.cluster_nearby_locations(
                locations, cluster_radius_meters
            )
        )
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "analyzing_clusters"})
        
        # Analyze clusters
        cluster_analysis = []
        for i, cluster in enumerate(clusters):
            if len(cluster) >= 3:  # Only consider clusters with 3+ hazards
                cluster_data = {
                    "cluster_id": i,
                    "hazard_count": len(cluster),
                    "center_lat": sum(loc.latitude for loc in cluster) / len(cluster),
                    "center_lon": sum(loc.longitude for loc in cluster) / len(cluster),
                    "hazard_types": list(set(
                        get_hazard_type_at_location(loc.latitude, loc.longitude)
                        for loc in cluster
                    ))
                }
                cluster_analysis.append(cluster_data)
        
        result = {
            "success": True,
            "total_hazards": len(active_hazards),
            "clusters_found": len(cluster_analysis),
            "cluster_radius_meters": cluster_radius_meters,
            "clusters": cluster_analysis,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        logger.info(
            "Hazard clustering completed",
            **result
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Hazard clustering failed: {e}")
        raise

# Helper functions (these would be implemented with actual AI/DB integration)

def run_hazard_detection(image_data: bytes, confidence_threshold: float) -> Dict[str, Any]:
    """Run hazard detection on image data
    
    This is a placeholder that would integrate with the actual AI model
    """
    # Simulate AI detection results
    return {
        "detections": [
            {
                "hazard_type": "pothole",
                "confidence": 0.85,
                "severity": "medium",
                "bbox": [100, 100, 200, 200]
            }
        ],
        "processing_time_ms": 150,
        "model_version": "1.0.0"
    }

def save_hazard_to_database(hazard_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Save hazard to database
    
    This is a placeholder that would implement actual database operations
    """
    # Simulate database save
    hazard_data["id"] = 12345  # Simulated ID
    hazard_data["created_at"] = datetime.utcnow().isoformat()
    return hazard_data

def process_single_hazard(hazard_id: int) -> bool:
    """Process a single hazard for updates
    
    This is a placeholder that would implement actual hazard processing
    """
    # Simulate processing
    return True

def update_hazard_severity_in_db(hazard_id: int, new_severity: str, user_id: int) -> bool:
    """Update hazard severity in database
    
    This is a placeholder that would implement actual database operations
    """
    # Simulate database update
    return True

def get_hazard_from_db(hazard_id: int) -> Optional[Dict[str, Any]]:
    """Get hazard data from database
    
    This is a placeholder that would implement actual database operations
    """
    # Simulate database query
    return {
        "id": hazard_id,
        "hazard_type": "pothole",
        "severity": "medium",
        "latitude": 40.7128,
        "longitude": -74.0060,
        "confidence_score": 0.85,
        "created_at": datetime.utcnow().isoformat()
    }

def get_all_active_hazards_from_db() -> List[Dict[str, Any]]:
    """Get all active hazards from database
    
    This is a placeholder that would implement actual database operations
    """
    # Simulate database query
    return [
        {
            "id": 1,
            "latitude": 40.7128,
            "longitude": -74.0060,
            "hazard_type": "pothole"
        },
        {
            "id": 2,
            "latitude": 40.7130,
            "longitude": -74.0062,
            "hazard_type": "debris"
        }
    ]

def get_hazard_type_at_location(latitude: float, longitude: float) -> str:
    """Get hazard type at specific location
    
    This is a placeholder that would implement actual database query
    """
    # Simulate lookup
    return "pothole"

# Export tasks
__all__ = [
    "process_hazard_image",
    "batch_process_hazards", 
    "update_hazard_severity",
    "cluster_nearby_hazards"
]
