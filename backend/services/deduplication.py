#!/usr/bin/env python3
"""
Spatial-Temporal Deduplication Service

This service handles deduplication of hazard reports by checking for existing
hazards within spatial and temporal proximity. Uses PostGIS for efficient
spatial queries and clustering algorithms for grouping similar reports.

Features:
- Spatial deduplication (within 50 meters)
- Temporal deduplication (within 5 minutes)
- Verification count increment
- Clustering of nearby reports
- PostGIS ST_DWithin for spatial queries
"""

import logging
from datetime import datetime, timedelta
from typing import List, Optional, Tuple, Dict, Any
from dataclasses import dataclass

import asyncpg
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, and_
from geoalchemy2 import functions as geofunc
from geoalchemy2.types import Geography
from shapely.geometry import Point
import structlog

from api.models import Hazard, HazardType, HazardStatus
from database.db import get_async_session

logger = structlog.get_logger(__name__)

@dataclass
class DeduplicationResult:
    """Result of deduplication check"""
    is_duplicate: bool
    existing_hazard_id: Optional[int] = None
    distance_meters: Optional[float] = None
    time_diff_minutes: Optional[float] = None
    verification_count: Optional[int] = None
    cluster_size: Optional[int] = None

class HazardDeduplicationService:
    """Service for deduplicating hazard reports"""
    
    def __init__(self, 
                 spatial_threshold_meters: float = 50.0,
                 temporal_threshold_minutes: float = 5.0):
        """Initialize deduplication service
        
        Args:
            spatial_threshold_meters: Maximum distance for considering duplicates
            temporal_threshold_minutes: Maximum time difference for considering duplicates
        """
        self.spatial_threshold = spatial_threshold_meters
        self.temporal_threshold = timedelta(minutes=temporal_threshold_minutes)
        
        logger.info(
            "Deduplication service initialized",
            spatial_threshold=spatial_threshold_meters,
            temporal_threshold_minutes=temporal_threshold_minutes
        )
    
    async def check_duplicate(self,
                            latitude: float,
                            longitude: float,
                            hazard_type: HazardType,
                            session: Optional[AsyncSession] = None) -> DeduplicationResult:
        """Check if a hazard report is a duplicate
        
        Args:
            latitude: Latitude of the hazard
            longitude: Longitude of the hazard
            hazard_type: Type of hazard
            session: Database session (optional, will create if not provided)
            
        Returns:
            DeduplicationResult with duplicate information
        """
        start_time = datetime.now()
        
        try:
            # Create session if not provided
            if session is None:
                async with get_async_session() as session:
                    return await self._check_duplicate_impl(
                        latitude, longitude, hazard_type, session
                    )
            else:
                return await self._check_duplicate_impl(
                    latitude, longitude, hazard_type, session
                )
                
        except Exception as e:
            logger.error(
                "Duplicate check failed",
                error=str(e),
                latitude=latitude,
                longitude=longitude,
                hazard_type=hazard_type.value,
                duration=(datetime.now() - start_time).total_seconds()
            )
            raise
    
    async def _check_duplicate_impl(self,
                                  latitude: float,
                                  longitude: float,
                                  hazard_type: HazardType,
                                  session: AsyncSession) -> DeduplicationResult:
        """Implementation of duplicate check"""
        # Create point geometry for the new hazard
        new_point = Point(longitude, latitude)
        
        # Calculate time threshold
        time_threshold = datetime.now() - self.temporal_threshold
        
        # Query for nearby hazards of the same type within spatial and temporal thresholds
        query = select(Hazard).where(
            and_(
                Hazard.hazard_type == hazard_type,
                Hazard.status == HazardStatus.ACTIVE,
                Hazard.created_at >= time_threshold,
                # Spatial query using PostGIS ST_DWithin
                geofunc.ST_DWithin(
                    Hazard.location,
                    geofunc.ST_GeographyFromText(f'SRID=4326;POINT({longitude} {latitude})'),
                    self.spatial_threshold
                )
            )
        ).order_by(
            # Order by distance to find closest match
            geofunc.ST_Distance(
                Hazard.location,
                geofunc.ST_GeographyFromText(f'SRID=4326;POINT({longitude} {latitude})')
            )
        ).limit(1)
        
        result = await session.execute(query)
        existing_hazard = result.scalar_one_or_none()
        
        if existing_hazard:
            # Calculate actual distance
            distance = await self._calculate_distance(
                session, latitude, longitude, 
                existing_hazard.latitude, existing_hazard.longitude
            )
            
            # Calculate time difference
            time_diff = datetime.now() - existing_hazard.created_at
            
            # This is a duplicate
            logger.info(
                "Duplicate hazard detected",
                existing_hazard_id=existing_hazard.id,
                distance_meters=distance,
                time_diff_minutes=time_diff.total_seconds() / 60,
                hazard_type=hazard_type.value
            )
            
            return DeduplicationResult(
                is_duplicate=True,
                existing_hazard_id=existing_hazard.id,
                distance_meters=distance,
                time_diff_minutes=time_diff.total_seconds() / 60,
                verification_count=existing_hazard.verification_count,
                cluster_size=await self._get_cluster_size(session, existing_hazard.id)
            )
        else:
            # No duplicate found
            return DeduplicationResult(is_duplicate=False)
    
    async def _calculate_distance(self,
                                session: AsyncSession,
                                lat1: float, lon1: float,
                                lat2: float, lon2: float) -> float:
        """Calculate distance between two points using PostGIS"""
        query = select(
            geofunc.ST_Distance(
                geofunc.ST_GeographyFromText(f'SRID=4326;POINT({lon1} {lat1})'),
                geofunc.ST_GeographyFromText(f'SRID=4326;POINT({lon2} {lat2})')
            )
        )
        
        result = await session.execute(query)
        distance = result.scalar()
        
        # Convert from meters to float
        return float(distance) if distance else 0.0
    
    async def _get_cluster_size(self, session: AsyncSession, hazard_id: int) -> int:
        """Get the size of the hazard cluster (number of related reports)"""
        # Get the hazard to find its location
        hazard_query = select(Hazard).where(Hazard.id == hazard_id)
        result = await session.execute(hazard_query)
        hazard = result.scalar_one()
        
        if not hazard:
            return 1
        
        # Count all hazards within spatial threshold (including this one)
        cluster_query = select(func.count(Hazard.id)).where(
            and_(
                Hazard.hazard_type == hazard.hazard_type,
                Hazard.status == HazardStatus.ACTIVE,
                geofunc.ST_DWithin(
                    Hazard.location,
                    hazard.location,
                    self.spatial_threshold * 2  # Use larger threshold for clustering
                )
            )
        )
        
        result = await session.execute(cluster_query)
        cluster_size = result.scalar()
        
        return cluster_size or 1
    
    async def increment_verification(self, 
                                   hazard_id: int,
                                   session: AsyncSession) -> bool:
        """Increment verification count for an existing hazard
        
        Args:
            hazard_id: ID of the hazard to update
            session: Database session
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Get the hazard
            query = select(Hazard).where(Hazard.id == hazard_id)
            result = await session.execute(query)
            hazard = result.scalar_one()
            
            if not hazard:
                logger.warning("Hazard not found for verification increment", hazard_id=hazard_id)
                return False
            
            # Increment verification count
            hazard.verification_count += 1
            await session.commit()
            
            logger.info(
                "Verification count incremented",
                hazard_id=hazard_id,
                new_count=hazard.verification_count
            )
            
            return True
            
        except Exception as e:
            logger.error(
                "Failed to increment verification count",
                hazard_id=hazard_id,
                error=str(e)
            )
            await session.rollback()
            return False
    
    async def find_nearby_hazards(self,
                                latitude: float,
                                longitude: float,
                                radius_meters: float = 1000.0,
                                hazard_types: Optional[List[HazardType]] = None,
                                session: Optional[AsyncSession] = None) -> List[Dict[str, Any]]:
        """Find all hazards within a specified radius
        
        Args:
            latitude: Center latitude
            longitude: Center longitude
            radius_meters: Search radius in meters
            hazard_types: Optional filter by hazard types
            session: Database session (optional)
            
        Returns:
            List of hazard information with distance
        """
        try:
            if session is None:
                async with get_async_session() as session:
                    return await self._find_nearby_hazards_impl(
                        latitude, longitude, radius_meters, hazard_types, session
                    )
            else:
                return await self._find_nearby_hazards_impl(
                    latitude, longitude, radius_meters, hazard_types, session
                )
                
        except Exception as e:
            logger.error(
                "Failed to find nearby hazards",
                error=str(e),
                latitude=latitude,
                longitude=longitude,
                radius_meters=radius_meters
            )
            return []
    
    async def _find_nearby_hazards_impl(self,
                                      latitude: float,
                                      longitude: float,
                                      radius_meters: float,
                                      hazard_types: Optional[List[HazardType]],
                                      session: AsyncSession) -> List[Dict[str, Any]]:
        """Implementation of nearby hazards search"""
        
        # Build base query
        query = select(
            Hazard.id,
            Hazard.hazard_type,
            Hazard.severity,
            Hazard.latitude,
            Hazard.longitude,
            Hazard.confidence_score,
            Hazard.verification_count,
            Hazard.status,
            Hazard.created_at,
            Hazard.image_url,
            geofunc.ST_Distance(
                Hazard.location,
                geofunc.ST_GeographyFromText(f'SRID=4326;POINT({longitude} {latitude})')
            ).label('distance_meters')
        ).where(
            and_(
                Hazard.status == HazardStatus.ACTIVE,
                geofunc.ST_DWithin(
                    Hazard.location,
                    geofunc.ST_GeographyFromText(f'SRID=4326;POINT({longitude} {latitude})'),
                    radius_meters
                )
            )
        )
        
        # Add hazard type filter if specified
        if hazard_types:
            query = query.where(Hazard.hazard_type.in_(hazard_types))
        
        # Order by distance and limit results
        query = query.order_by('distance_meters').limit(50)
        
        result = await session.execute(query)
        hazards = result.all()
        
        # Convert to list of dictionaries
        nearby_hazards = []
        for hazard in hazards:
            nearby_hazards.append({
                'id': hazard.id,
                'hazard_type': hazard.hazard_type.value,
                'severity': hazard.severity.value,
                'latitude': float(hazard.latitude),
                'longitude': float(hazard.longitude),
                'confidence_score': float(hazard.confidence_score) if hazard.confidence_score else None,
                'verification_count': hazard.verification_count,
                'status': hazard.status.value,
                'created_at': hazard.created_at.isoformat(),
                'image_url': hazard.image_url,
                'distance_meters': float(hazard.distance_meters)
            })
        
        logger.info(
            "Found nearby hazards",
            count=len(nearby_hazards),
            center_lat=latitude,
            center_lon=longitude,
            radius_meters=radius_meters
        )
        
        return nearby_hazards
    
    async def get_hazard_clusters(self,
                                session: AsyncSession,
                                min_cluster_size: int = 3) -> List[Dict[str, Any]]:
        """Find hazard clusters (areas with multiple similar reports)
        
        Args:
            session: Database session
            min_cluster_size: Minimum number of hazards to form a cluster
            
        Returns:
            List of cluster information
        """
        try:
            # This is a complex query that groups nearby hazards
            # For simplicity, we'll use a basic clustering approach
            
            # Get all active hazards
            query = select(Hazard).where(Hazard.status == HazardStatus.ACTIVE)
            result = await session.execute(query)
            hazards = result.scalars().all()
            
            # Simple clustering based on spatial proximity
            clusters = []
            processed_hazards = set()
            
            for hazard in hazards:
                if hazard.id in processed_hazards:
                    continue
                
                # Find nearby hazards
                nearby = await self._find_nearby_hazards_impl(
                    float(hazard.latitude),
                    float(hazard.longitude),
                    self.spatial_threshold * 3,  # Use larger threshold for clustering
                    [hazard.hazard_type],
                    session
                )
                
                if len(nearby) >= min_cluster_size:
                    # Calculate cluster center
                    center_lat = sum(h['latitude'] for h in nearby) / len(nearby)
                    center_lon = sum(h['longitude'] for h in nearby) / len(nearby)
                    
                    cluster = {
                        'center_latitude': center_lat,
                        'center_longitude': center_lon,
                        'hazard_type': hazard.hazard_type.value,
                        'hazard_count': len(nearby),
                        'max_severity': max(h['severity'] for h in nearby),
                        'avg_confidence': sum(h['confidence_score'] or 0 for h in nearby) / len(nearby),
                        'hazard_ids': [h['id'] for h in nearby]
                    }
                    
                    clusters.append(cluster)
                    
                    # Mark as processed
                    for nearby_hazard in nearby:
                        processed_hazards.add(nearby_hazard['id'])
            
            logger.info(
                "Found hazard clusters",
                cluster_count=len(clusters),
                min_cluster_size=min_cluster_size
            )
            
            return clusters
            
        except Exception as e:
            logger.error(
                "Failed to get hazard clusters",
                error=str(e),
                min_cluster_size=min_cluster_size
            )
            return []

# Global deduplication service instance
deduplication_service = HazardDeduplicationService()

async def get_deduplication_service() -> HazardDeduplicationService:
    """Get the global deduplication service instance"""
    return deduplication_service
