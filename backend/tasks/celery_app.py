#!/usr/bin/env python3
"""
Celery Application for Road Hazard Detection

This module configures Celery for background task processing.
Handles asynchronous tasks like hazard processing, notifications,
and data cleanup.

Features:
- Celery configuration with Redis broker
- Task scheduling and monitoring
- Error handling and retries
- Task result tracking
- Distributed task processing
"""

import os
from datetime import timedelta
from typing import Dict, Any

from celery import Celery
from celery.signals import task_prerun, task_postrun, task_failure
import structlog

from core.config import get_settings

logger = structlog.get_logger(__name__)

# Get settings
settings = get_settings()

# Create Celery application
celery_app = Celery(
    "road_hazard_detection",
    broker=settings.REDIS_URL,
    backend=settings.REDIS_URL,
    include=[
        "tasks.hazard_tasks",
        "tasks.notification_tasks",
        "tasks.maintenance_tasks",
        "tasks.analytics_tasks"
    ]
)

# Celery configuration
celery_app.conf.update(
    # Broker settings
    broker_url=settings.REDIS_URL,
    result_backend=settings.REDIS_URL,
    
    # Task serialization
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    
    # Task routing
    task_routes={
        "tasks.hazard_tasks.*": {"queue": "hazard_processing"},
        "tasks.notification_tasks.*": {"queue": "notifications"},
        "tasks.maintenance_tasks.*": {"queue": "maintenance"},
        "tasks.analytics_tasks.*": {"queue": "analytics"},
    },
    
    # Worker settings
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    worker_max_tasks_per_child=1000,
    
    # Task execution settings
    task_default_queue="default",
    task_default_exchange="default",
    task_default_routing_key="default",
    
    # Result settings
    result_expires=3600,  # 1 hour
    result_compression="gzip",
    
    # Retry settings
    task_default_retry_delay=60,  # 1 minute
    task_default_max_retries=3,
    
    # Beat scheduler settings
    beat_schedule={
        # Cleanup old data every hour
        "cleanup-old-data": {
            "task": "tasks.maintenance_tasks.cleanup_old_data",
            "schedule": timedelta(hours=1),
        },
        
        # Update hazard analytics every 30 minutes
        "update-hazard-analytics": {
            "task": "tasks.analytics_tasks.update_hazard_analytics",
            "schedule": timedelta(minutes=30),
        },
        
        # Check for stale hazards every 15 minutes
        "check-stale-hazards": {
            "task": "tasks.maintenance_tasks.check_stale_hazards",
            "schedule": timedelta(minutes=15),
        },
        
        # Send daily summary reports
        "daily-summary-report": {
            "task": "tasks.analytics_tasks.daily_summary_report",
            "schedule": timedelta(hours=24),
        },
        
        # Cleanup expired tokens every 6 hours
        "cleanup-expired-tokens": {
            "task": "tasks.maintenance_tasks.cleanup_expired_tokens",
            "schedule": timedelta(hours=6),
        },
    },
    
    # Monitoring settings
    worker_send_task_events=True,
    task_send_sent_event=True,
    
    # Security settings
    worker_hijack_root_logger=False,
    worker_log_color=False,
    
    # Performance settings
    broker_connection_retry_on_startup=True,
    broker_connection_retry=True,
    broker_connection_max_retries=10,
    broker_connection_retry_delay=5,
)

# Celery signals for logging
@task_prerun.connect
def task_prerun_handler(sender=None, task_id=None, task=None, args=None, kwargs=None, **kwds):
    """Log task start"""
    logger.info(
        "Task started",
        task_name=task.name if task else "unknown",
        task_id=task_id,
        args_count=len(args) if args else 0,
        kwargs_count=len(kwargs) if kwargs else 0
    )

@task_postrun.connect
def task_postrun_handler(sender=None, task_id=None, task=None, args=None, kwargs=None, retval=None, **kwds):
    """Log task completion"""
    logger.info(
        "Task completed",
        task_name=task.name if task else "unknown",
        task_id=task_id,
        success=retval is not None
    )

@task_failure.connect
def task_failure_handler(sender=None, task_id=None, exception=None, **kwds):
    """Log task failure"""
    logger.error(
        "Task failed",
        task_name=sender.name if sender else "unknown",
        task_id=task_id,
        error=str(exception)
    )

# Task base class with common functionality
class BaseTask(celery_app.Task):
    """Base class for all tasks with common functionality"""
    
    def on_failure(self, exc, task_id, args, kwargs, einfo):
        """Handle task failure"""
        logger.error(
            "Task execution failed",
            task_name=self.name,
            task_id=task_id,
            error=str(exc),
            traceback=str(einfo) if einfo else None
        )
        
        # Call parent failure handler
        super().on_failure(exc, task_id, args, kwargs, einfo)
    
    def on_retry(self, exc, task_id, args, kwargs, einfo):
        """Handle task retry"""
        logger.warning(
            "Task retry scheduled",
            task_name=self.name,
            task_id=task_id,
            error=str(exc),
            retry_count=self.request.retries
        )
        
        # Call parent retry handler
        super().on_retry(exc, task_id, args, kwargs, einfo)
    
    def on_success(self, retval, task_id, args, kwargs):
        """Handle task success"""
        logger.info(
            "Task executed successfully",
            task_name=self.name,
            task_id=task_id
        )
        
        # Call parent success handler
        super().on_success(retval, task_id, args, kwargs)

# Health check task
@celery_app.task(bind=True, base=BaseTask)
def health_check(self):
    """Health check task for Celery workers"""
    try:
        from database.db import get_database_status
        import asyncio
        
        # Check database connectivity
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        db_status = loop.run_until_complete(get_database_status())
        loop.close()
        
        return {
            "status": "healthy",
            "task_id": self.request.id,
            "worker": self.request.hostname,
            "database": db_status,
            "timestamp": self.request.now
        }
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise

# Task to get worker statistics
@celery_app.task(bind=True, base=BaseTask)
def get_worker_stats(self):
    """Get statistics about Celery workers"""
    try:
        inspect = celery_app.control.inspect()
        
        # Get active tasks
        active_tasks = inspect.active()
        
        # Get scheduled tasks
        scheduled_tasks = inspect.scheduled()
        
        # Get reserved tasks
        reserved_tasks = inspect.reserved()
        
        # Get worker stats
        stats = inspect.stats()
        
        return {
            "task_id": self.request.id,
            "worker": self.request.hostname,
            "active_tasks": active_tasks,
            "scheduled_tasks": scheduled_tasks,
            "reserved_tasks": reserved_tasks,
            "stats": stats,
            "timestamp": self.request.now
        }
        
    except Exception as e:
        logger.error(f"Failed to get worker stats: {e}")
        raise

# Utility function to create and submit tasks
def submit_task(task_name: str, args: tuple = (), kwargs: dict = None, 
                queue: str = None, countdown: int = None, eta=None):
    """Submit a task to Celery
    
    Args:
        task_name: Name of the task to execute
        args: Positional arguments for the task
        kwargs: Keyword arguments for the task
        queue: Queue to submit task to
        countdown: Delay in seconds before task execution
        eta: Specific datetime for task execution
        
    Returns:
        AsyncResult object for the task
    """
    try:
        kwargs = kwargs or {}
        
        # Submit task
        result = celery_app.send_task(
            task_name,
            args=args,
            kwargs=kwargs,
            queue=queue,
            countdown=countdown,
            eta=eta
        )
        
        logger.info(
            "Task submitted",
            task_name=task_name,
            task_id=result.id,
            queue=queue or "default",
            countdown=countdown,
            args_count=len(args),
            kwargs_count=len(kwargs)
        )
        
        return result
        
    except Exception as e:
        logger.error(
            f"Failed to submit task {task_name}: {e}"
        )
        raise

# Utility function to get task status
def get_task_status(task_id: str) -> Dict[str, Any]:
    """Get status of a specific task
    
    Args:
        task_id: ID of the task to check
        
    Returns:
        Dictionary with task status information
    """
    try:
        result = celery_app.AsyncResult(task_id)
        
        return {
            "task_id": task_id,
            "status": result.status,
            "result": result.result if result.ready() else None,
            "traceback": result.traceback if result.failed() else None,
            "date_done": result.date_done,
            "worker": result.info.get("worker") if result.info else None
        }
        
    except Exception as e:
        logger.error(f"Failed to get task status {task_id}: {e}")
        return {
            "task_id": task_id,
            "status": "UNKNOWN",
            "error": str(e)
        }

# Initialize Celery application
def init_celery():
    """Initialize Celery application"""
    try:
        # Test Redis connection
        celery_app.broker_connection().ensure_connection(max_retries=3)
        
        logger.info("Celery application initialized successfully")
        return celery_app
        
    except Exception as e:
        logger.error(f"Failed to initialize Celery: {e}")
        raise

# Export Celery app and utilities
__all__ = [
    "celery_app",
    "BaseTask",
    "health_check",
    "get_worker_stats",
    "submit_task",
    "get_task_status",
    "init_celery"
]
