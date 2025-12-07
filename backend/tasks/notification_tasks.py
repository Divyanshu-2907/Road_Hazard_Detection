#!/usr/bin/env python3
"""
Notification Tasks

This module contains Celery tasks for sending notifications through
various channels including push notifications, SMS, email, and WebSocket.

Features:
- Push notifications via Firebase Cloud Messaging
- SMS notifications via Twilio
- Email notifications via SendGrid
- WebSocket real-time notifications
- Notification batching and deduplication
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

from celery import current_task
import structlog

from tasks.celery_app import celery_app, BaseTask
from core.config import get_settings
from websocket.server import get_connection_manager

logger = structlog.get_logger(__name__)

@dataclass
class NotificationMessage:
    """Notification message structure"""
    recipient_id: int
    recipient_email: str
    recipient_phone: Optional[str] = None
    title: str
    body: str
    data: Optional[Dict[str, Any]] = None
    priority: str = "normal"  # low, normal, high
    channels: List[str] = None  # push, sms, email, websocket
    
    def __post_init__(self):
        if self.channels is None:
            self.channels = ["websocket"]

@celery_app.task(bind=True, base=BaseTask)
def send_push_notification(self, notification: Dict[str, Any]):
    """Send push notification via Firebase Cloud Messaging
    
    Args:
        notification: Notification data
        
    Returns:
        Dictionary with send result
    """
    try:
        settings = get_settings()
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "initialization"})
        
        # Initialize Firebase Admin SDK
        import firebase_admin
        from firebase_admin import credentials, messaging
        
        if not firebase_admin._apps:
            if settings.FCM_CREDENTIALS_PATH:
                cred = credentials.Certificate(settings.FCM_CREDENTIALS_PATH)
                firebase_admin.initialize_app(cred)
            else:
                logger.warning("FCM credentials not configured")
                return {"success": False, "error": "FCM not configured"}
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "building_message"})
        
        # Build message
        message = messaging.Message(
            notification=messaging.Notification(
                title=notification["title"],
                body=notification["body"]
            ),
            data=notification.get("data", {}),
            topic=f"user_{notification['recipient_id']}"
        )
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "sending"})
        
        # Send message
        response = messaging.send(message)
        
        result = {
            "success": True,
            "message_id": response,
            "recipient_id": notification["recipient_id"],
            "title": notification["title"],
            "timestamp": datetime.utcnow().isoformat()
        }
        
        logger.info(
            "Push notification sent successfully",
            **result
        )
        
        return result
        
    except Exception as e:
        logger.error(
            f"Push notification failed: {e}",
            recipient_id=notification.get("recipient_id")
        )
        return {
            "success": False,
            "error": str(e),
            "recipient_id": notification.get("recipient_id"),
            "timestamp": datetime.utcnow().isoformat()
        }

@celery_app.task(bind=True, base=BaseTask)
def send_sms_notification(self, notification: Dict[str, Any]):
    """Send SMS notification via Twilio
    
    Args:
        notification: Notification data
        
    Returns:
        Dictionary with send result
    """
    try:
        settings = get_settings()
        
        if not all([settings.TWILIO_ACCOUNT_SID, settings.TWILIO_AUTH_TOKEN, settings.TWILIO_FROM_NUMBER]):
            logger.warning("Twilio not configured")
            return {"success": False, "error": "Twilio not configured"}
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "initialization"})
        
        # Initialize Twilio client
        from twilio.rest import Client
        
        client = Client(settings.TWILIO_ACCOUNT_SID, settings.TWILIO_AUTH_TOKEN)
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "sending"})
        
        # Send SMS
        message = client.messages.create(
            body=f"{notification['title']}: {notification['body']}",
            from_=settings.TWILIO_FROM_NUMBER,
            to=notification["recipient_phone"]
        )
        
        result = {
            "success": True,
            "message_id": message.sid,
            "recipient_phone": notification["recipient_phone"],
            "recipient_id": notification["recipient_id"],
            "title": notification["title"],
            "timestamp": datetime.utcnow().isoformat()
        }
        
        logger.info(
            "SMS notification sent successfully",
            **result
        )
        
        return result
        
    except Exception as e:
        logger.error(
            f"SMS notification failed: {e}",
            recipient_id=notification.get("recipient_id"),
            recipient_phone=notification.get("recipient_phone")
        )
        return {
            "success": False,
            "error": str(e),
            "recipient_id": notification.get("recipient_id"),
            "timestamp": datetime.utcnow().isoformat()
        }

@celery_app.task(bind=True, base=BaseTask)
def send_email_notification(self, notification: Dict[str, Any]):
    """Send email notification via SendGrid
    
    Args:
        notification: Notification data
        
    Returns:
        Dictionary with send result
    """
    try:
        settings = get_settings()
        
        if not settings.SENDGRID_API_KEY:
            logger.warning("SendGrid not configured")
            return {"success": False, "error": "SendGrid not configured"}
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "initialization"})
        
        # Initialize SendGrid
        import sendgrid
        from sendgrid.helpers.mail import Mail, Email, To, Content
        
        sg = sendgrid.SendGridAPIClient(api_key=settings.SENDGRID_API_KEY)
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "building_message"})
        
        # Build email
        from_email = Email("noreply@roadhazard.com")
        to_email = To(notification["recipient_email"])
        subject = notification["title"]
        content = Content("text/plain", notification["body"])
        
        mail = Mail(from_email, to_email, subject, content)
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "sending"})
        
        # Send email
        response = sg.client.mail.send.post(request_body=mail.get())
        
        success = response.status_code == 202
        
        result = {
            "success": success,
            "status_code": response.status_code,
            "recipient_email": notification["recipient_email"],
            "recipient_id": notification["recipient_id"],
            "title": notification["title"],
            "timestamp": datetime.utcnow().isoformat()
        }
        
        if success:
            logger.info(
                "Email notification sent successfully",
                **result
            )
        else:
            logger.error(
                "Email notification failed",
                **result,
                response_body=response.body
            )
        
        return result
        
    except Exception as e:
        logger.error(
            f"Email notification failed: {e}",
            recipient_id=notification.get("recipient_id"),
            recipient_email=notification.get("recipient_email")
        )
        return {
            "success": False,
            "error": str(e),
            "recipient_id": notification.get("recipient_id"),
            "timestamp": datetime.utcnow().isoformat()
        }

@celery_app.task(bind=True, base=BaseTask)
def send_websocket_notification(self, notification: Dict[str, Any]):
    """Send notification via WebSocket to connected clients
    
    Args:
        notification: Notification data
        
    Returns:
        Dictionary with send result
    """
    try:
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "websocket_connection"})
        
        # Get connection manager
        connection_manager = asyncio.run(get_connection_manager())
        
        # Build WebSocket message
        websocket_message = {
            "type": "notification",
            "notification": {
                "title": notification["title"],
                "body": notification["body"],
                "data": notification.get("data", {}),
                "priority": notification.get("priority", "normal"),
                "timestamp": datetime.utcnow().isoformat()
            }
        }
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "sending"})
        
        # Send to user
        asyncio.run(connection_manager.send_user_message(
            websocket_message,
            notification["recipient_id"]
        ))
        
        result = {
            "success": True,
            "recipient_id": notification["recipient_id"],
            "title": notification["title"],
            "channel": "websocket",
            "timestamp": datetime.utcnow().isoformat()
        }
        
        logger.info(
            "WebSocket notification sent successfully",
            **result
        )
        
        return result
        
    except Exception as e:
        logger.error(
            f"WebSocket notification failed: {e}",
            recipient_id=notification.get("recipient_id")
        )
        return {
            "success": False,
            "error": str(e),
            "recipient_id": notification.get("recipient_id"),
            "timestamp": datetime.utcnow().isoformat()
        }

@celery_app.task(bind=True, base=BaseTask)
def send_multichannel_notification(self, notification_data: Dict[str, Any]):
    """Send notification through multiple channels
    
    Args:
        notification_data: Complete notification data with channels
        
    Returns:
        Dictionary with results for each channel
    """
    try:
        # Create notification message
        notification = NotificationMessage(**notification_data)
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "initialization"})
        
        results = {}
        
        # Send through each configured channel
        if "push" in notification.channels:
            self.update_state(state="PROCESSING", meta={"stage": "push_notification"})
            push_result = send_push_notification.delay(
                {
                    "recipient_id": notification.recipient_id,
                    "title": notification.title,
                    "body": notification.body,
                    "data": notification.data
                }
            )
            results["push"] = push_result.id
        
        if "sms" in notification.channels and notification.recipient_phone:
            self.update_state(state="PROCESSING", meta={"stage": "sms_notification"})
            sms_result = send_sms_notification.delay(
                {
                    "recipient_id": notification.recipient_id,
                    "recipient_phone": notification.recipient_phone,
                    "title": notification.title,
                    "body": notification.body
                }
            )
            results["sms"] = sms_result.id
        
        if "email" in notification.channels:
            self.update_state(state="PROCESSING", meta={"stage": "email_notification"})
            email_result = send_email_notification.delay(
                {
                    "recipient_id": notification.recipient_id,
                    "recipient_email": notification.recipient_email,
                    "title": notification.title,
                    "body": notification.body
                }
            )
            results["email"] = email_result.id
        
        if "websocket" in notification.channels:
            self.update_state(state="PROCESSING", meta={"stage": "websocket_notification"})
            websocket_result = send_websocket_notification.delay(
                {
                    "recipient_id": notification.recipient_id,
                    "title": notification.title,
                    "body": notification.body,
                    "data": notification.data,
                    "priority": notification.priority
                }
            )
            results["websocket"] = websocket_result.id
        
        final_result = {
            "success": True,
            "notification_id": f"notif_{notification.recipient_id}_{datetime.utcnow().timestamp()}",
            "recipient_id": notification.recipient_id,
            "channels_sent": notification.channels,
            "task_ids": results,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        logger.info(
            "Multichannel notification initiated",
            **final_result
        )
        
        return final_result
        
    except Exception as e:
        logger.error(
            f"Multichannel notification failed: {e}",
            recipient_id=notification_data.get("recipient_id")
        )
        raise

@celery_app.task(bind=True, base=BaseTask)
def send_bulk_notifications(self, notifications: List[Dict[str, Any]]):
    """Send notifications in bulk
    
    Args:
        notifications: List of notification data
        
    Returns:
        Dictionary with bulk send results
    """
    try:
        sent_count = 0
        failed_count = 0
        task_ids = []
        
        for i, notification_data in enumerate(notifications):
            try:
                # Update progress
                progress = int((i / len(notifications)) * 100)
                self.update_state(
                    state="PROCESSING",
                    meta={"progress": progress, "current_recipient": notification_data.get("recipient_id")}
                )
                
                # Send notification
                task = send_multichannel_notification.delay(notification_data)
                task_ids.append(task.id)
                sent_count += 1
                
            except Exception as e:
                logger.error(f"Failed to queue notification for user {notification_data.get('recipient_id')}: {e}")
                failed_count += 1
        
        result = {
            "success": True,
            "total_notifications": len(notifications),
            "sent_count": sent_count,
            "failed_count": failed_count,
            "task_ids": task_ids,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        logger.info(
            "Bulk notification sending completed",
            **result
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Bulk notification sending failed: {e}")
        raise

@celery_app.task(bind=True, base=BaseTask)
def send_hazard_alert_notification(self, hazard_data: Dict[str, Any], nearby_users: List[int]):
    """Send hazard alert to nearby users
    
    Args:
        hazard_data: Hazard information
        nearby_users: List of user IDs to notify
        
    Returns:
        Dictionary with alert results
    """
    try:
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "preparing_alerts"})
        
        # Get user information for nearby users
        user_info = get_user_info_bulk(nearby_users)
        
        # Create notifications for each user
        notifications = []
        for user in user_info:
            notification = {
                "recipient_id": user["id"],
                "recipient_email": user["email"],
                "recipient_phone": user.get("phone"),
                "title": f"Hazard Alert: {hazard_data['hazard_type'].title()}",
                "body": f"A {hazard_data['hazard_type']} has been detected nearby. Please proceed with caution.",
                "data": {
                    "hazard_id": hazard_data["id"],
                    "hazard_type": hazard_data["hazard_type"],
                    "severity": hazard_data["severity"],
                    "latitude": hazard_data["latitude"],
                    "longitude": hazard_data["longitude"],
                    "confidence_score": hazard_data.get("confidence_score"),
                    "image_url": hazard_data.get("image_url")
                },
                "priority": "high" if hazard_data["severity"] == "high" else "normal",
                "channels": ["websocket", "push"]  # Real-time channels for alerts
            }
            notifications.append(notification)
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "sending_alerts"})
        
        # Send bulk notifications
        if notifications:
            bulk_result = send_bulk_notifications.delay(notifications)
        else:
            bulk_result = None
        
        result = {
            "success": True,
            "hazard_id": hazard_data["id"],
            "hazard_type": hazard_data["hazard_type"],
            "nearby_users_count": len(nearby_users),
            "notifications_sent": len(notifications),
            "bulk_task_id": bulk_result.id if bulk_result else None,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        logger.info(
            "Hazard alert notifications sent",
            **result
        )
        
        return result
        
    except Exception as e:
        logger.error(
            f"Hazard alert notification failed: {e}",
            hazard_id=hazard_data.get("id")
        )
        raise

# Helper functions

def get_user_info_bulk(user_ids: List[int]) -> List[Dict[str, Any]]:
    """Get user information for multiple users
    
    This is a placeholder that would implement actual database queries
    """
    # Simulate user data
    users = []
    for user_id in user_ids:
        users.append({
            "id": user_id,
            "email": f"user{user_id}@example.com",
            "phone": f"+1234567890{user_id % 10}"  # Simulated phone
        })
    return users

# Export tasks
__all__ = [
    "send_push_notification",
    "send_sms_notification", 
    "send_email_notification",
    "send_websocket_notification",
    "send_multichannel_notification",
    "send_bulk_notifications",
    "send_hazard_alert_notification"
]
