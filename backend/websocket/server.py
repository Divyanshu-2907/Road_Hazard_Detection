#!/usr/bin/env python3
"""
WebSocket Server for Road Hazard Detection

This module provides the WebSocket endpoints for real-time communication.
Handles location updates, hazard alerts, and connection management.

Features:
- WebSocket endpoint for real-time communication
- JWT token authentication
- Location update handling
- Real-time hazard alerts
- Connection health monitoring
- Automatic cleanup of stale connections
"""

import asyncio
import logging
from typing import Optional, Dict, Any
from datetime import datetime

from fastapi import WebSocket, WebSocketDisconnect, Query, HTTPException
from fastapi.routing import APIRouter
import structlog

from websocket.connection_manager import WebSocketConnectionManager, get_connection_manager
from services.geospatial import get_geospatial_service
from services.deduplication import get_deduplication_service

logger = structlog.get_logger(__name__)

# Create WebSocket router
websocket_router = APIRouter()

@websocket_router.websocket("/ws/{token}")
async def websocket_endpoint(websocket: WebSocket, token: str):
    """Main WebSocket endpoint for real-time communication
    
    Args:
        websocket: WebSocket connection
        token: JWT authentication token
    """
    connection_manager = await get_connection_manager()
    connection_id = None
    
    try:
        # Authenticate the connection
        user_id, email = await connection_manager.authenticate_websocket(websocket, token)
        
        # Establish connection
        connection_id = await connection_manager.connect(websocket, user_id, email)
        
        logger.info(
            "WebSocket client connected",
            user_id=user_id,
            email=email,
            connection_id=connection_id
        )
        
        # Handle messages
        while True:
            try:
                # Receive message with timeout
                message = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                await handle_websocket_message(connection_manager, connection_id, message)
                
            except asyncio.TimeoutError:
                # Send ping to keep connection alive
                ping_message = {
                    "type": "ping",
                    "timestamp": datetime.utcnow().isoformat()
                }
                await connection_manager.send_personal_message(ping_message, connection_id)
                
            except WebSocketDisconnect:
                logger.info(
                    "WebSocket client disconnected",
                    user_id=user_id,
                    connection_id=connection_id
                )
                break
                
            except Exception as e:
                logger.error(
                    f"Error handling WebSocket message: {e}",
                    user_id=user_id,
                    connection_id=connection_id
                )
                break
    
    except HTTPException:
        # Authentication failed, already handled
        pass
    
    except Exception as e:
        logger.error(
            f"WebSocket connection error: {e}",
            user_id=user_id if 'user_id' in locals() else None
        )
    
    finally:
        # Clean up connection
        if connection_id:
            await connection_manager.disconnect(connection_id)

async def handle_websocket_message(connection_manager: WebSocketConnectionManager, 
                                 connection_id: str, 
                                 message: str):
    """Handle incoming WebSocket messages
    
    Args:
        connection_manager: Connection manager instance
        connection_id: Connection ID
        message: Message content
    """
    try:
        # Parse message
        data = parse_websocket_message(message)
        if not data:
            return
        
        message_type = data.get("type")
        user = connection_manager.active_connections.get(connection_id)
        
        if not user:
            logger.warning(f"Connection not found: {connection_id}")
            return
        
        # Update last ping time
        user.last_ping = datetime.utcnow()
        
        # Handle different message types
        if message_type == "location_update":
            await handle_location_update(connection_manager, user, data)
        elif message_type == "ping_response":
            await handle_ping_response(connection_manager, user, data)
        elif message_type == "subscribe_alerts":
            await handle_subscribe_alerts(connection_manager, user, data)
        elif message_type == "get_nearby_hazards":
            await handle_get_nearby_hazards(connection_manager, user, data)
        else:
            logger.warning(f"Unknown message type: {message_type}")
            
            # Send error response
            error_message = {
                "type": "error",
                "error": f"Unknown message type: {message_type}",
                "timestamp": datetime.utcnow().isoformat()
            }
            await connection_manager.send_personal_message(error_message, connection_id)
    
    except Exception as e:
        logger.error(f"Error handling WebSocket message: {e}")
        
        # Send error message
        error_message = {
            "type": "error",
            "error": "Failed to process message",
            "timestamp": datetime.utcnow().isoformat()
        }
        await connection_manager.send_personal_message(error_message, connection_id)

def parse_websocket_message(message: str) -> Optional[Dict[str, Any]]:
    """Parse WebSocket message
    
    Args:
        message: Raw message string
        
    Returns:
        Parsed message data or None if invalid
    """
    try:
        import json
        return json.loads(message)
    except json.JSONDecodeError:
        logger.warning(f"Invalid JSON message: {message}")
        return None

async def handle_location_update(connection_manager: WebSocketConnectionManager,
                               user,
                               data: Dict[str, Any]):
    """Handle location update message
    
    Args:
        connection_manager: Connection manager
        user: Connected user object
        data: Message data
    """
    try:
        # Extract location data
        location_data = data.get("location", {})
        
        # Validate required fields
        if "latitude" not in location_data or "longitude" not in location_data:
            raise ValueError("Missing latitude or longitude in location data")
        
        # Update user location
        await connection_manager.update_user_location(user.connection_id, location_data)
        
        # Check for nearby hazards and send alerts
        await check_nearby_hazards(connection_manager, user, location_data)
        
        # Send confirmation
        response = {
            "type": "location_update_confirmed",
            "timestamp": datetime.utcnow().isoformat(),
            "location": location_data
        }
        await connection_manager.send_personal_message(response, user.connection_id)
        
        logger.debug(
            "Location update processed",
            user_id=user.user_id,
            latitude=location_data.get("latitude"),
            longitude=location_data.get("longitude")
        )
        
    except Exception as e:
        logger.error(f"Failed to handle location update: {e}")
        
        error_response = {
            "type": "location_update_error",
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }
        await connection_manager.send_personal_message(error_response, user.connection_id)

async def check_nearby_hazards(connection_manager: WebSocketConnectionManager,
                             user,
                             location_data: Dict[str, Any]):
    """Check for nearby hazards and send alerts
    
    Args:
        connection_manager: Connection manager
        user: Connected user object
        location_data: Location data
    """
    try:
        geospatial_service = await get_geospatial_service()
        
        latitude = float(location_data["latitude"])
        longitude = float(location_data["longitude"])
        
        # Find hazards within 2km
        nearby_hazards = await geospatial_service.find_hazards_in_radius(
            center_lat=latitude,
            center_lon=longitude,
            radius_meters=2000,
            limit=10
        )
        
        if nearby_hazards:
            # Send hazard alerts
            for hazard in nearby_hazards:
                alert_message = {
                    "type": "nearby_hazard",
                    "hazard": hazard,
                    "timestamp": datetime.utcnow().isoformat()
                }
                await connection_manager.send_personal_message(alert_message, user.connection_id)
            
            logger.info(
                "Sent nearby hazard alerts",
                user_id=user.user_id,
                hazard_count=len(nearby_hazards),
                latitude=latitude,
                longitude=longitude
            )
        
    except Exception as e:
        logger.error(f"Failed to check nearby hazards: {e}")

async def handle_ping_response(connection_manager: WebSocketConnectionManager,
                             user,
                             data: Dict[str, Any]):
    """Handle ping response message
    
    Args:
        connection_manager: Connection manager
        user: Connected user object
        data: Message data
    """
    # Update last ping time
    user.last_ping = datetime.utcnow()
    
    logger.debug(
        "Ping response received",
        user_id=user.user_id,
        connection_id=user.connection_id
    )

async def handle_subscribe_alerts(connection_manager: WebSocketConnectionManager,
                                user,
                                data: Dict[str, Any]):
    """Handle alert subscription message
    
    Args:
        connection_manager: Connection manager
        user: Connected user object
        data: Message data
    """
    # For now, all users automatically receive alerts
    # This could be extended to support alert filtering
    
    response = {
        "type": "alert_subscription_confirmed",
        "subscribed": True,
        "timestamp": datetime.utcnow().isoformat()
    }
    await connection_manager.send_personal_message(response, user.connection_id)
    
    logger.info(
        "User subscribed to alerts",
        user_id=user.user_id,
        connection_id=user.connection_id
    )

async def handle_get_nearby_hazards(connection_manager: WebSocketConnectionManager,
                                  user,
                                  data: Dict[str, Any]):
    """Handle get nearby hazards request
    
    Args:
        connection_manager: Connection manager
        user: Connected user object
        data: Message data
    """
    try:
        if not user.current_location:
            error_response = {
                "type": "nearby_hazards_error",
                "error": "Location not available",
                "timestamp": datetime.utcnow().isoformat()
            }
            await connection_manager.send_personal_message(error_response, user.connection_id)
            return
        
        geospatial_service = await get_geospatial_service()
        
        latitude = user.current_location["latitude"]
        longitude = user.current_location["longitude"]
        
        # Get search radius from request or use default
        radius_meters = data.get("radius_meters", 1000)
        
        # Find nearby hazards
        nearby_hazards = await geospatial_service.find_hazards_in_radius(
            center_lat=latitude,
            center_lon=longitude,
            radius_meters=radius_meters,
            limit=20
        )
        
        response = {
            "type": "nearby_hazards_response",
            "hazards": nearby_hazards,
            "search_center": {"latitude": latitude, "longitude": longitude},
            "search_radius_meters": radius_meters,
            "timestamp": datetime.utcnow().isoformat()
        }
        await connection_manager.send_personal_message(response, user.connection_id)
        
        logger.info(
            "Nearby hazards request processed",
            user_id=user.user_id,
            hazard_count=len(nearby_hazards),
            radius_meters=radius_meters
        )
        
    except Exception as e:
        logger.error(f"Failed to get nearby hazards: {e}")
        
        error_response = {
            "type": "nearby_hazards_error",
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }
        await connection_manager.send_personal_message(error_response, user.connection_id)

# Background task for connection maintenance
async def start_websocket_maintenance():
    """Start background tasks for WebSocket connection maintenance"""
    connection_manager = await get_connection_manager()
    
    async def maintenance_loop():
        while True:
            try:
                # Ping all connections
                await connection_manager.ping_connections()
                
                # Clean up stale connections
                await connection_manager.cleanup_stale_connections()
                
                # Log connection stats
                stats = connection_manager.get_connection_stats()
                logger.info(
                    "WebSocket maintenance completed",
                    **stats
                )
                
                # Wait before next maintenance cycle
                await asyncio.sleep(60)  # 1 minute
                
            except Exception as e:
                logger.error(f"WebSocket maintenance error: {e}")
                await asyncio.sleep(60)
    
    # Start maintenance task
    asyncio.create_task(maintenance_loop())
    logger.info("WebSocket maintenance task started")

# Utility function to send hazard alerts to nearby users
async def broadcast_hazard_alert(hazard_data: Dict[str, Any]):
    """Broadcast hazard alert to nearby users
    
    Args:
        hazard_data: Hazard information
    """
    try:
        connection_manager = await get_connection_manager()
        
        from websocket.connection_manager import HazardAlert
        
        # Create hazard alert
        alert = HazardAlert(
            hazard_id=hazard_data["id"],
            hazard_type=hazard_data["hazard_type"],
            severity=hazard_data["severity"],
            latitude=float(hazard_data["latitude"]),
            longitude=float(hazard_data["longitude"]),
            confidence_score=hazard_data.get("confidence_score"),
            image_url=hazard_data.get("image_url")
        )
        
        # Send alert to nearby users
        await connection_manager.send_hazard_alert(alert)
        
    except Exception as e:
        logger.error(f"Failed to broadcast hazard alert: {e}")

# Export router and utilities
__all__ = [
    "websocket_router",
    "start_websocket_maintenance",
    "broadcast_hazard_alert"
]
