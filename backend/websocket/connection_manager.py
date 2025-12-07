#!/usr/bin/env python3
"""
WebSocket Connection Manager for Road Hazard Detection

This module manages WebSocket connections for real-time hazard alerts
and location updates. Handles user authentication, connection tracking,
and message broadcasting.

Features:
- WebSocket connection management
- User authentication via JWT tokens
- Location tracking and caching
- Real-time alert broadcasting
- Connection health monitoring
- Redis integration for location caching
"""

import json
import logging
import asyncio
from typing import Dict, List, Optional, Set, Any
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
import uuid

import redis.asyncio as redis
from fastapi import WebSocket, WebSocketDisconnect, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import JWTError, jwt
import structlog

from core.config import get_settings
from core.security import verify_token

logger = structlog.get_logger(__name__)

@dataclass
class ConnectedUser:
    """Information about a connected user"""
    user_id: int
    email: str
    websocket: WebSocket
    connected_at: datetime
    last_ping: datetime
    current_location: Optional[Dict[str, float]] = None
    location_updated_at: Optional[datetime] = None
    connection_id: str = ""
    
    def __post_init__(self):
        if not self.connection_id:
            self.connection_id = str(uuid.uuid4())

@dataclass
class LocationUpdate:
    """User location update"""
    user_id: int
    latitude: float
    longitude: float
    accuracy: Optional[float] = None
    speed: Optional[float] = None
    heading: Optional[float] = None
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.utcnow()

@dataclass
class HazardAlert:
    """Real-time hazard alert"""
    hazard_id: int
    hazard_type: str
    severity: str
    latitude: float
    longitude: float
    distance_meters: float
    confidence_score: Optional[float] = None
    image_url: Optional[str] = None
    created_at: datetime = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.utcnow()

class WebSocketConnectionManager:
    """Manages WebSocket connections and real-time communication"""
    
    def __init__(self):
        """Initialize connection manager"""
        self.settings = get_settings()
        self.active_connections: Dict[str, ConnectedUser] = {}  # connection_id -> user
        self.user_connections: Dict[int, List[str]] = {}  # user_id -> list of connection_ids
        self.redis_client: Optional[redis.Redis] = None
        
        # Security
        self.security = HTTPBearer()
        
        logger.info("WebSocket connection manager initialized")
    
    async def initialize_redis(self):
        """Initialize Redis client for location caching"""
        try:
            self.redis_client = redis.from_url(
                self.settings.REDIS_URL,
                encoding="utf-8",
                decode_responses=True
            )
            
            # Test connection
            await self.redis_client.ping()
            logger.info("Redis connection established for WebSocket manager")
            
        except Exception as e:
            logger.error(f"Failed to initialize Redis: {e}")
            self.redis_client = None
    
    async def connect(self, websocket: WebSocket, user_id: int, email: str) -> str:
        """Accept and register a WebSocket connection
        
        Args:
            websocket: WebSocket connection
            user_id: User ID from JWT token
            email: User email
            
        Returns:
            Connection ID
        """
        try:
            await websocket.accept()
            
            # Create connected user object
            connected_user = ConnectedUser(
                user_id=user_id,
                email=email,
                websocket=websocket,
                connected_at=datetime.utcnow(),
                last_ping=datetime.utcnow()
            )
            
            # Store connection
            self.active_connections[connected_user.connection_id] = connected_user
            
            # Update user connections mapping
            if user_id not in self.user_connections:
                self.user_connections[user_id] = []
            self.user_connections[user_id].append(connected_user.connection_id)
            
            logger.info(
                "WebSocket connection established",
                user_id=user_id,
                email=email,
                connection_id=connected_user.connection_id,
                total_connections=len(self.active_connections)
            )
            
            # Send welcome message
            await self.send_personal_message({
                "type": "connection_established",
                "connection_id": connected_user.connection_id,
                "timestamp": datetime.utcnow().isoformat(),
                "message": "Connected to Road Hazard Detection service"
            }, connected_user.connection_id)
            
            return connected_user.connection_id
            
        except Exception as e:
            logger.error(f"Failed to establish WebSocket connection: {e}")
            raise
    
    async def disconnect(self, connection_id: str):
        """Remove a WebSocket connection
        
        Args:
            connection_id: Connection ID to remove
        """
        if connection_id not in self.active_connections:
            return
        
        user = self.active_connections[connection_id]
        
        try:
            # Close WebSocket if still open
            await user.websocket.close()
        except Exception:
            pass  # Connection might already be closed
        
        # Remove from active connections
        del self.active_connections[connection_id]
        
        # Update user connections mapping
        if user.user_id in self.user_connections:
            if connection_id in self.user_connections[user.user_id]:
                self.user_connections[user.user_id].remove(connection_id)
            
            # Remove user entry if no more connections
            if not self.user_connections[user.user_id]:
                del self.user_connections[user.user_id]
        
        # Remove from Redis cache
        await self._remove_user_from_cache(user.user_id)
        
        logger.info(
            "WebSocket connection closed",
            user_id=user.user_id,
            connection_id=connection_id,
            total_connections=len(self.active_connections)
        )
    
    async def authenticate_websocket(self, websocket: WebSocket, token: str) -> tuple[int, str]:
        """Authenticate WebSocket connection using JWT token
        
        Args:
            websocket: WebSocket connection
            token: JWT token from query parameter
            
        Returns:
            Tuple of (user_id, email)
            
        Raises:
            HTTPException if authentication fails
        """
        try:
            # Verify JWT token
            payload = verify_token(token)
            user_id = payload.get("sub")
            email = payload.get("email")
            
            if not user_id or not email:
                raise HTTPException(status_code=401, detail="Invalid token payload")
            
            return int(user_id), email
            
        except JWTError as e:
            logger.warning(f"WebSocket authentication failed: {e}")
            raise HTTPException(status_code=401, detail="Invalid authentication token")
        except Exception as e:
            logger.error(f"WebSocket authentication error: {e}")
            raise HTTPException(status_code=500, detail="Authentication failed")
    
    async def send_personal_message(self, message: Dict[str, Any], connection_id: str):
        """Send a message to a specific connection
        
        Args:
            message: Message to send
            connection_id: Target connection ID
        """
        if connection_id not in self.active_connections:
            logger.warning(f"Connection not found: {connection_id}")
            return
        
        try:
            user = self.active_connections[connection_id]
            await user.websocket.send_text(json.dumps(message))
            
            logger.debug(
                "Personal message sent",
                connection_id=connection_id,
                user_id=user.user_id,
                message_type=message.get("type")
            )
            
        except Exception as e:
            logger.error(
                f"Failed to send personal message to {connection_id}: {e}"
            )
            # Connection might be broken, remove it
            await self.disconnect(connection_id)
    
    async def send_user_message(self, message: Dict[str, Any], user_id: int):
        """Send a message to all connections for a user
        
        Args:
            message: Message to send
            user_id: Target user ID
        """
        if user_id not in self.user_connections:
            logger.debug(f"No active connections for user {user_id}")
            return
        
        # Send to all user connections
        connection_ids = self.user_connections[user_id].copy()
        for connection_id in connection_ids:
            await self.send_personal_message(message, connection_id)
    
    async def broadcast_to_all(self, message: Dict[str, Any]):
        """Broadcast message to all connected users
        
        Args:
            message: Message to broadcast
        """
        if not self.active_connections:
            return
        
        connection_ids = list(self.active_connections.keys())
        for connection_id in connection_ids:
            await self.send_personal_message(message, connection_id)
        
        logger.info(
            "Message broadcasted to all users",
            message_type=message.get("type"),
            recipient_count=len(connection_ids)
        )
    
    async def update_user_location(self, connection_id: str, location_data: Dict[str, Any]):
        """Update user's current location
        
        Args:
            connection_id: Connection ID
            location_data: Location data with lat, lon, accuracy, etc.
        """
        if connection_id not in self.active_connections:
            return
        
        try:
            user = self.active_connections[connection_id]
            
            # Validate location data
            latitude = location_data.get("latitude")
            longitude = location_data.get("longitude")
            
            if latitude is None or longitude is None:
                logger.warning(f"Invalid location data for connection {connection_id}")
                return
            
            # Update user location
            user.current_location = {
                "latitude": float(latitude),
                "longitude": float(longitude),
                "accuracy": float(location_data.get("accuracy", 0)),
                "speed": float(location_data.get("speed", 0)),
                "heading": float(location_data.get("heading", 0))
            }
            user.location_updated_at = datetime.utcnow()
            
            # Cache in Redis
            await self._cache_user_location(user.user_id, user.current_location)
            
            logger.debug(
                "User location updated",
                user_id=user.user_id,
                connection_id=connection_id,
                latitude=latitude,
                longitude=longitude
            )
            
        except Exception as e:
            logger.error(f"Failed to update user location: {e}")
    
    async def _cache_user_location(self, user_id: int, location: Dict[str, float]):
        """Cache user location in Redis
        
        Args:
            user_id: User ID
            location: Location data
        """
        if not self.redis_client:
            return
        
        try:
            # Create location data with timestamp
            cache_data = {
                **location,
                "timestamp": datetime.utcnow().isoformat()
            }
            
            # Store in Redis with 5-minute TTL
            cache_key = f"user_location:{user_id}"
            await self.redis_client.setex(
                cache_key,
                timedelta(minutes=5),
                json.dumps(cache_data)
            )
            
        except Exception as e:
            logger.error(f"Failed to cache user location: {e}")
    
    async def _remove_user_from_cache(self, user_id: int):
        """Remove user location from cache
        
        Args:
            user_id: User ID
        """
        if not self.redis_client:
            return
        
        try:
            cache_key = f"user_location:{user_id}"
            await self.redis_client.delete(cache_key)
            
        except Exception as e:
            logger.error(f"Failed to remove user from cache: {e}")
    
    async def get_nearby_users(self, latitude: float, longitude: float, radius_meters: float) -> List[int]:
        """Get users within specified radius of a location
        
        Args:
            latitude: Center latitude
            longitude: Center longitude
            radius_meters: Search radius in meters
            
        Returns:
            List of user IDs within radius
        """
        if not self.redis_client:
            return []
        
        try:
            # Get all user location keys
            pattern = "user_location:*"
            keys = await self.redis_client.keys(pattern)
            
            nearby_users = []
            
            for key in keys:
                try:
                    # Get location data
                    location_data = await self.redis_client.get(key)
                    if not location_data:
                        continue
                    
                    location = json.loads(location_data)
                    user_lat = location.get("latitude")
                    user_lon = location.get("longitude")
                    
                    if user_lat is None or user_lon is None:
                        continue
                    
                    # Calculate distance (simplified, should use proper geospatial calculation)
                    distance = self._calculate_distance(
                        latitude, longitude, user_lat, user_lon
                    )
                    
                    if distance <= radius_meters:
                        user_id = int(key.split(":")[1])
                        nearby_users.append(user_id)
                        
                except Exception as e:
                    logger.debug(f"Failed to process location key {key}: {e}")
                    continue
            
            logger.info(
                "Found nearby users",
                center_lat=latitude,
                center_lon=longitude,
                radius_meters=radius_meters,
                user_count=len(nearby_users)
            )
            
            return nearby_users
            
        except Exception as e:
            logger.error(f"Failed to get nearby users: {e}")
            return []
    
    def _calculate_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Calculate distance between two points in meters (simplified)"""
        # This is a simplified distance calculation
        # In production, use proper Haversine formula or PostGIS
        import math
        
        R = 6371000  # Earth's radius in meters
        
        lat1_rad = math.radians(lat1)
        lat2_rad = math.radians(lat2)
        delta_lat = math.radians(lat2 - lat1)
        delta_lon = math.radians(lon2 - lon1)
        
        a = (math.sin(delta_lat/2)**2 + 
             math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(delta_lon/2)**2)
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
        
        return R * c
    
    async def send_hazard_alert(self, hazard_alert: HazardAlert):
        """Send hazard alert to nearby users
        
        Args:
            hazard_alert: Hazard alert data
        """
        # Get nearby users
        nearby_users = await self.get_nearby_users(
            hazard_alert.latitude,
            hazard_alert.longitude,
            2000  # 2km radius for alerts
        )
        
        # Create alert message
        alert_message = {
            "type": "hazard_alert",
            "alert": asdict(hazard_alert),
            "timestamp": datetime.utcnow().isoformat()
        }
        
        # Send to nearby users
        for user_id in nearby_users:
            await self.send_user_message(alert_message, user_id)
        
        logger.info(
            "Hazard alert sent",
            hazard_id=hazard_alert.hazard_id,
            nearby_users_count=len(nearby_users),
            hazard_type=hazard_alert.hazard_type
        )
    
    async def ping_connections(self):
        """Ping all connections to check health"""
        if not self.active_connections:
            return
        
        ping_message = {
            "type": "ping",
            "timestamp": datetime.utcnow().isoformat()
        }
        
        connection_ids = list(self.active_connections.keys())
        for connection_id in connection_ids:
            await self.send_personal_message(ping_message, connection_id)
    
    async def cleanup_stale_connections(self):
        """Remove stale connections (no recent ping)"""
        if not self.active_connections:
            return
        
        stale_threshold = timedelta(minutes=5)  # 5 minutes without ping
        current_time = datetime.utcnow()
        
        connection_ids = list(self.active_connections.keys())
        for connection_id in connection_ids:
            if connection_id in self.active_connections:
                user = self.active_connections[connection_id]
                if current_time - user.last_ping > stale_threshold:
                    logger.info(
                        "Removing stale connection",
                        connection_id=connection_id,
                        user_id=user.user_id,
                        last_ping=user.last_ping
                    )
                    await self.disconnect(connection_id)
    
    def get_connection_stats(self) -> Dict[str, Any]:
        """Get connection statistics
        
        Returns:
            Dictionary with connection statistics
        """
        total_connections = len(self.active_connections)
        unique_users = len(self.user_connections)
        
        # Users with location data
        users_with_location = sum(
            1 for user in self.active_connections.values()
            if user.current_location
        )
        
        return {
            "total_connections": total_connections,
            "unique_users": unique_users,
            "users_with_location": users_with_location,
            "connections_per_user": total_connections / max(1, unique_users),
            "timestamp": datetime.utcnow().isoformat()
        }

# Global connection manager instance
connection_manager = WebSocketConnectionManager()

async def get_connection_manager() -> WebSocketConnectionManager:
    """Get the global connection manager instance"""
    return connection_manager
