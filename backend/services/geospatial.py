#!/usr/bin/env python3
"""
Geospatial Service for Road Hazard Detection

This service provides geospatial calculations and queries using PostGIS.
Includes distance calculations, spatial indexing, and location-based queries.

Features:
- Distance calculations using Haversine and PostGIS
- Spatial indexing for performance
- Bounding box queries
- Location clustering
- Geographic coordinate transformations
"""

import logging
import math
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, and_, or_
from geoalchemy2 import functions as geofunc
from geoalchemy2.types import Geography
import structlog

from api.models import Hazard, HazardType, HazardStatus
from database.db import get_async_session

logger = structlog.get_logger(__name__)

@dataclass
class BoundingBox:
    """Bounding box for spatial queries"""
    min_lat: float
    max_lat: float
    min_lon: float
    max_lon: float
    
    def contains(self, lat: float, lon: float) -> bool:
        """Check if a point is within the bounding box"""
        return (self.min_lat <= lat <= self.max_lat and 
                self.min_lon <= lon <= self.max_lon)
    
    @classmethod
    def from_center_and_radius(cls, center_lat: float, center_lon: float, radius_km: float) -> 'BoundingBox':
        """Create bounding box from center point and radius"""
        # Approximate conversion (1 degree ≈ 111 km)
        lat_offset = radius_km / 111.0
        lon_offset = radius_km / (111.0 * math.cos(math.radians(center_lat)))
        
        return cls(
            min_lat=center_lat - lat_offset,
            max_lat=center_lat + lat_offset,
            min_lon=center_lon - lon_offset,
            max_lon=center_lon + lon_offset
        )

@dataclass
class LocationPoint:
    """Geographic location point"""
    latitude: float
    longitude: float
    
    def distance_to(self, other: 'LocationPoint') -> float:
        """Calculate distance to another point using Haversine formula"""
        return haversine_distance(self.latitude, self.longitude, other.latitude, other.longitude)

class GeospatialService:
    """Service for geospatial calculations and queries"""
    
    def __init__(self):
        """Initialize geospatial service"""
        logger.info("Geospatial service initialized")
    
    async def calculate_distance(self,
                                lat1: float, lon1: float,
                                lat2: float, lon2: float,
                                use_postgis: bool = True,
                                session: Optional[AsyncSession] = None) -> float:
        """Calculate distance between two points
        
        Args:
            lat1, lon1: First point coordinates
            lat2, lon2: Second point coordinates
            use_postgis: Use PostGIS for calculation if available
            session: Database session (required if use_postgis=True)
            
        Returns:
            Distance in meters
        """
        if use_postgis and session:
            try:
                return await self._calculate_distance_postgis(
                    lat1, lon1, lat2, lon2, session
                )
            except Exception as e:
                logger.warning(
                    "PostGIS distance calculation failed, falling back to Haversine",
                    error=str(e)
                )
        
        # Fallback to Haversine formula
        return haversine_distance(lat1, lon1, lat2, lon2) * 1000  # Convert km to meters
    
    async def _calculate_distance_postgis(self,
                                        lat1: float, lon1: float,
                                        lat2: float, lon2: float,
                                        session: AsyncSession) -> float:
        """Calculate distance using PostGIS ST_Distance"""
        query = select(
            geofunc.ST_Distance(
                geofunc.ST_GeographyFromText(f'SRID=4326;POINT({lon1} {lat1})'),
                geofunc.ST_GeographyFromText(f'SRID=4326;POINT({lon2} {lat2})')
            )
        )
        
        result = await session.execute(query)
        distance = result.scalar()
        
        return float(distance) if distance else 0.0
    
    async def find_hazards_in_radius(self,
                                   center_lat: float,
                                   center_lon: float,
                                   radius_meters: float,
                                   hazard_types: Optional[List[HazardType]] = None,
                                   limit: int = 100,
                                   session: Optional[AsyncSession] = None) -> List[Dict[str, Any]]:
        """Find hazards within a specified radius
        
        Args:
            center_lat, center_lon: Center coordinates
            radius_meters: Search radius in meters
            hazard_types: Optional filter by hazard types
            limit: Maximum number of results
            session: Database session
            
        Returns:
            List of hazards with distance information
        """
        try:
            if session is None:
                async with get_async_session() as session:
                    return await self._find_hazards_in_radius_impl(
                        center_lat, center_lon, radius_meters, hazard_types, limit, session
                    )
            else:
                return await self._find_hazards_in_radius_impl(
                    center_lat, center_lon, radius_meters, hazard_types, limit, session
                )
                
        except Exception as e:
            logger.error(
                "Failed to find hazards in radius",
                error=str(e),
                center_lat=center_lat,
                center_lon=center_lon,
                radius_meters=radius_meters
            )
            return []
    
    async def _find_hazards_in_radius_impl(self,
                                         center_lat: float,
                                         center_lon: float,
                                         radius_meters: float,
                                         hazard_types: Optional[List[HazardType]],
                                         limit: int,
                                         session: AsyncSession) -> List[Dict[str, Any]]:
        """Implementation of radius search"""
        
        # Build query with distance calculation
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
                geofunc.ST_GeographyFromText(f'SRID=4326;POINT({center_lon} {center_lat})')
            ).label('distance_meters')
        ).where(
            and_(
                Hazard.status == HazardStatus.ACTIVE,
                geofunc.ST_DWithin(
                    Hazard.location,
                    geofunc.ST_GeographyFromText(f'SRID=4326;POINT({center_lon} {center_lat})'),
                    radius_meters
                )
            )
        )
        
        # Add hazard type filter if specified
        if hazard_types:
            query = query.where(Hazard.hazard_type.in_(hazard_types))
        
        # Order by distance and limit results
        query = query.order_by('distance_meters').limit(limit)
        
        result = await session.execute(query)
        hazards = result.all()
        
        # Convert to list of dictionaries
        found_hazards = []
        for hazard in hazards:
            found_hazards.append({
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
            "Found hazards in radius",
            count=len(found_hazards),
            center_lat=center_lat,
            center_lon=center_lon,
            radius_meters=radius_meters
        )
        
        return found_hazards
    
    async def find_hazards_in_bounding_box(self,
                                         bbox: BoundingBox,
                                         hazard_types: Optional[List[HazardType]] = None,
                                         limit: int = 500,
                                         session: Optional[AsyncSession] = None) -> List[Dict[str, Any]]:
        """Find hazards within a bounding box
        
        Args:
            bbox: Bounding box to search within
            hazard_types: Optional filter by hazard types
            limit: Maximum number of results
            session: Database session
            
        Returns:
            List of hazards within the bounding box
        """
        try:
            if session is None:
                async with get_async_session() as session:
                    return await self._find_hazards_in_bbox_impl(
                        bbox, hazard_types, limit, session
                    )
            else:
                return await self._find_hazards_in_bbox_impl(
                    bbox, hazard_types, limit, session
                )
                
        except Exception as e:
            logger.error(
                "Failed to find hazards in bounding box",
                error=str(e),
                bbox=bbox
            )
            return []
    
    async def _find_hazards_in_bbox_impl(self,
                                       bbox: BoundingBox,
                                       hazard_types: Optional[List[HazardType]],
                                       limit: int,
                                       session: AsyncSession) -> List[Dict[str, Any]]:
        """Implementation of bounding box search"""
        
        # Build query using bounding box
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
            Hazard.image_url
        ).where(
            and_(
                Hazard.status == HazardStatus.ACTIVE,
                Hazard.latitude.between(bbox.min_lat, bbox.max_lat),
                Hazard.longitude.between(bbox.min_lon, bbox.max_lon)
            )
        )
        
        # Add hazard type filter if specified
        if hazard_types:
            query = query.where(Hazard.hazard_type.in_(hazard_types))
        
        # Order by creation date (newest first) and limit results
        query = query.order_by(Hazard.created_at.desc()).limit(limit)
        
        result = await session.execute(query)
        hazards = result.all()
        
        # Convert to list of dictionaries
        found_hazards = []
        for hazard in hazards:
            found_hazards.append({
                'id': hazard.id,
                'hazard_type': hazard.hazard_type.value,
                'severity': hazard.severity.value,
                'latitude': float(hazard.latitude),
                'longitude': float(hazard.longitude),
                'confidence_score': float(hazard.confidence_score) if hazard.confidence_score else None,
                'verification_count': hazard.verification_count,
                'status': hazard.status.value,
                'created_at': hazard.created_at.isoformat(),
                'image_url': hazard.image_url
            })
        
        logger.info(
            "Found hazards in bounding box",
            count=len(found_hazards),
            bbox=bbox
        )
        
        return found_hazards
    
    async def get_hazard_density_heatmap(self,
                                       bbox: BoundingBox,
                                       grid_size: int = 50,
                                       session: Optional[AsyncSession] = None) -> Dict[str, Any]:
        """Generate hazard density heatmap data
        
        Args:
            bbox: Bounding box for the heatmap
            grid_size: Size of the grid (grid_size x grid_size)
            session: Database session
            
        Returns:
            Dictionary with grid data and metadata
        """
        try:
            if session is None:
                async with get_async_session() as session:
                    return await self._generate_heatmap_impl(bbox, grid_size, session)
            else:
                return await self._generate_heatmap_impl(bbox, grid_size, session)
                
        except Exception as e:
            logger.error(
                "Failed to generate hazard density heatmap",
                error=str(e),
                bbox=bbox,
                grid_size=grid_size
            )
            return {'grid': [], 'metadata': {}}
    
    async def _generate_heatmap_impl(self,
                                   bbox: BoundingBox,
                                   grid_size: int,
                                   session: AsyncSession) -> Dict[str, Any]:
        """Implementation of heatmap generation"""
        
        # Calculate grid cell size
        lat_step = (bbox.max_lat - bbox.min_lat) / grid_size
        lon_step = (bbox.max_lon - bbox.min_lon) / grid_size
        
        # Initialize grid
        grid = [[0 for _ in range(grid_size)] for _ in range(grid_size)]
        
        # Get all hazards in the bounding box
        hazards = await self._find_hazards_in_bbox_impl(bbox, None, 10000, session)
        
        # Count hazards in each grid cell
        for hazard in hazards:
            lat, lon = hazard['latitude'], hazard['longitude']
            
            # Calculate grid position
            grid_x = int((lon - bbox.min_lon) / lon_step)
            grid_y = int((lat - bbox.min_lat) / lat_step)
            
            # Ensure within bounds
            if 0 <= grid_x < grid_size and 0 <= grid_y < grid_size:
                grid[grid_y][grid_x] += 1
        
        # Find maximum density for normalization
        max_density = max(max(row) for row in grid) if grid else 1
        
        # Prepare heatmap data
        heatmap_data = []
        for y in range(grid_size):
            for x in range(grid_size):
                if grid[y][x] > 0:
                    # Calculate actual coordinates for this grid cell
                    cell_lat = bbox.min_lat + (y + 0.5) * lat_step
                    cell_lon = bbox.min_lon + (x + 0.5) * lon_step
                    
                    heatmap_data.append({
                        'latitude': cell_lat,
                        'longitude': cell_lon,
                        'intensity': grid[y][x] / max_density,  # Normalized intensity
                        'count': grid[y][x]
                    })
        
        metadata = {
            'bbox': {
                'min_lat': bbox.min_lat,
                'max_lat': bbox.max_lat,
                'min_lon': bbox.min_lon,
                'max_lon': bbox.max_lon
            },
            'grid_size': grid_size,
            'total_hazards': len(hazards),
            'max_density': max_density,
            'cell_size_km': {
                'latitude': lat_step * 111,  # Approximate km per degree latitude
                'longitude': lon_step * 111 * math.cos(math.radians((bbox.min_lat + bbox.max_lat) / 2))
            }
        }
        
        logger.info(
            "Generated hazard density heatmap",
            total_hazards=len(hazards),
            grid_cells=len(heatmap_data),
            max_density=max_density
        )
        
        return {
            'heatmap_data': heatmap_data,
            'metadata': metadata
        }
    
    async def cluster_nearby_locations(self,
                                      locations: List[LocationPoint],
                                      cluster_radius_meters: float = 100.0) -> List[List[LocationPoint]]:
        """Cluster nearby locations using simple distance-based clustering
        
        Args:
            locations: List of location points to cluster
            cluster_radius_meters: Maximum distance within a cluster
            
        Returns:
            List of clusters (each cluster is a list of location points)
        """
        if not locations:
            return []
        
        clusters = []
        unprocessed = locations.copy()
        
        while unprocessed:
            # Start a new cluster with the first unprocessed location
            current_cluster = [unprocessed.pop(0)]
            
            # Find all locations within cluster radius of any point in the current cluster
            cluster_changed = True
            while cluster_changed:
                cluster_changed = False
                
                for i, location in enumerate(unprocessed):
                    # Check if this location is within radius of any cluster member
                    for cluster_member in current_cluster:
                        distance = location.distance_to(cluster_member) * 1000  # Convert km to m
                        
                        if distance <= cluster_radius_meters:
                            # Add to cluster
                            current_cluster.append(unprocessed.pop(i))
                            cluster_changed = True
                            break
                    
                    if cluster_changed:
                        break
            
            clusters.append(current_cluster)
        
        logger.info(
            "Clustered locations",
            total_locations=len(locations),
            cluster_count=len(clusters),
            avg_cluster_size=sum(len(c) for c in clusters) / len(clusters) if clusters else 0
        )
        
        return clusters

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate the great circle distance between two points on earth
    
    Args:
        lat1, lon1: First point coordinates in decimal degrees
        lat2, lon2: Second point coordinates in decimal degrees
        
    Returns:
        Distance in kilometers
    """
    # Convert decimal degrees to radians
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a))
    
    # Radius of earth in kilometers (mean radius)
    r = 6371.0
    
    return c * r

# Global geospatial service instance
geospatial_service = GeospatialService()

async def get_geospatial_service() -> GeospatialService:
    """Get the global geospatial service instance"""
    return geospatial_service
