#!/usr/bin/env python3
"""
Maintenance Tasks

This module contains Celery tasks for system maintenance, cleanup,
and health monitoring. Handles data retention, performance optimization,
and system health checks.

Features:
- Database cleanup and maintenance
- Old data removal
- Stale hazard detection
- Token cleanup
- Performance monitoring
- Health checks
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional

from celery import current_task
import structlog

from tasks.celery_app import celery_app, BaseTask
from core.config import get_settings
from database.db import get_async_session

logger = structlog.get_logger(__name__)

@celery_app.task(bind=True, base=BaseTask)
def cleanup_old_data(self):
    """Clean up old data from database
    
    Removes old resolved hazards, expired tokens, and other temporary data.
    """
    try:
        settings = get_settings()
        cleanup_stats = {
            "hazards_removed": 0,
            "alerts_removed": 0,
            "tokens_removed": 0,
            "logs_removed": 0,
            "total_removed": 0
        }
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "hazard_cleanup"})
        
        # Clean up old resolved hazards (older than 30 days)
        cutoff_date = datetime.utcnow() - timedelta(days=30)
        hazards_removed = cleanup_old_hazards(cutoff_date)
        cleanup_stats["hazards_removed"] = hazards_removed
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "alert_cleanup"})
        
        # Clean up old alerts (older than 7 days)
        alert_cutoff = datetime.utcnow() - timedelta(days=7)
        alerts_removed = cleanup_old_alerts(alert_cutoff)
        cleanup_stats["alerts_removed"] = alerts_removed
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "token_cleanup"})
        
        # Clean up expired tokens
        tokens_removed = cleanup_expired_tokens()
        cleanup_stats["tokens_removed"] = tokens_removed
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "log_cleanup"})
        
        # Clean up old application logs (older than 90 days)
        log_cutoff = datetime.utcnow() - timedelta(days=90)
        logs_removed = cleanup_old_logs(log_cutoff)
        cleanup_stats["logs_removed"] = logs_removed
        
        # Calculate total
        cleanup_stats["total_removed"] = sum(cleanup_stats.values())
        
        result = {
            "success": True,
            "cleanup_stats": cleanup_stats,
            "cutoff_dates": {
                "hazards": cutoff_date.isoformat(),
                "alerts": alert_cutoff.isoformat(),
                "logs": log_cutoff.isoformat()
            },
            "timestamp": datetime.utcnow().isoformat()
        }
        
        logger.info(
            "Old data cleanup completed",
            **result
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Old data cleanup failed: {e}")
        raise

@celery_app.task(bind=True, base=BaseTask)
def check_stale_hazards(self):
    """Check for and update stale hazards
    
    Identifies hazards that haven't been verified recently and may need
    attention or resolution.
    """
    try:
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "finding_stale_hazards"})
        
        # Find stale hazards (no verification in 7 days)
        stale_threshold = datetime.utcnow() - timedelta(days=7)
        stale_hazards = find_stale_hazards(stale_threshold)
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "processing_stale_hazards"})
        
        updated_count = 0
        auto_resolved_count = 0
        
        for hazard in stale_hazards:
            # Check if hazard should be auto-resolved
            if should_auto_resolve_hazard(hazard):
                resolve_hazard(hazard["id"], "auto_resolved")
                auto_resolved_count += 1
            else:
                # Mark for review
                mark_hazard_for_review(hazard["id"])
                updated_count += 1
        
        result = {
            "success": True,
            "stale_hazards_found": len(stale_hazards),
            "hazards_marked_for_review": updated_count,
            "hazards_auto_resolved": auto_resolved_count,
            "stale_threshold_days": 7,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        logger.info(
            "Stale hazard check completed",
            **result
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Stale hazard check failed: {e}")
        raise

@celery_app.task(bind=True, base=BaseTask)
def cleanup_expired_tokens(self):
    """Clean up expired authentication tokens
    
    Removes expired JWT tokens, refresh tokens, and password reset tokens.
    """
    try:
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "token_cleanup"})
        
        cleanup_stats = {
            "refresh_tokens_removed": 0,
            "password_reset_tokens_removed": 0,
            "email_verification_tokens_removed": 0,
            "total_removed": 0
        }
        
        # Clean up expired refresh tokens
        refresh_cutoff = datetime.utcnow() - timedelta(days=30)
        refresh_removed = cleanup_expired_refresh_tokens(refresh_cutoff)
        cleanup_stats["refresh_tokens_removed"] = refresh_removed
        
        # Clean up expired password reset tokens
        reset_cutoff = datetime.utcnow() - timedelta(hours=2)
        reset_removed = cleanup_expired_password_reset_tokens(reset_cutoff)
        cleanup_stats["password_reset_tokens_removed"] = reset_removed
        
        # Clean up expired email verification tokens
        email_cutoff = datetime.utcnow() - timedelta(hours=24)
        email_removed = cleanup_expired_email_verification_tokens(email_cutoff)
        cleanup_stats["email_verification_tokens_removed"] = email_removed
        
        # Calculate total
        cleanup_stats["total_removed"] = sum(cleanup_stats.values())
        
        result = {
            "success": True,
            "cleanup_stats": cleanup_stats,
            "cutoff_dates": {
                "refresh_tokens": refresh_cutoff.isoformat(),
                "password_reset_tokens": reset_cutoff.isoformat(),
                "email_verification_tokens": email_cutoff.isoformat()
            },
            "timestamp": datetime.utcnow().isoformat()
        }
        
        logger.info(
            "Expired token cleanup completed",
            **result
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Expired token cleanup failed: {e}")
        raise

@celery_app.task(bind=True, base=BaseTask)
def optimize_database(self):
    """Optimize database performance
    
    Runs database optimization tasks like vacuum, analyze, and index rebuild.
    """
    try:
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "vacuum_analyze"})
        
        # Run VACUUM and ANALYZE on PostgreSQL
        vacuum_result = run_database_vacuum_analyze()
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "index_maintenance"})
        
        # Check and rebuild fragmented indexes
        index_result = maintain_database_indexes()
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "statistics_update"})
        
        # Update table statistics
        stats_result = update_table_statistics()
        
        result = {
            "success": True,
            "vacuum_result": vacuum_result,
            "index_result": index_result,
            "stats_result": stats_result,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        logger.info(
            "Database optimization completed",
            **result
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Database optimization failed: {e}")
        raise

@celery_app.task(bind=True, base=BaseTask)
def system_health_check(self):
    """Perform comprehensive system health check
    
    Checks database connectivity, Redis connectivity, disk space, memory usage,
    and other system health indicators.
    """
    try:
        health_results = {}
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "database_health"})
        
        # Database health check
        health_results["database"] = check_database_health()
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "redis_health"})
        
        # Redis health check
        health_results["redis"] = check_redis_health()
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "disk_space"})
        
        # Disk space check
        health_results["disk_space"] = check_disk_space()
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "memory_usage"})
        
        # Memory usage check
        health_results["memory"] = check_memory_usage()
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "service_status"})
        
        # Service status check
        health_results["services"] = check_service_status()
        
        # Calculate overall health
        overall_health = "healthy"
        for component, status in health_results.items():
            if isinstance(status, dict) and status.get("status") != "healthy":
                overall_health = "degraded"
                break
        
        result = {
            "success": True,
            "overall_health": overall_health,
            "components": health_results,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        logger.info(
            "System health check completed",
            overall_health=overall_health,
            components_count=len(health_results)
        )
        
        return result
        
    except Exception as e:
        logger.error(f"System health check failed: {e}")
        raise

@celery_app.task(bind=True, base=BaseTask)
def backup_database(self):
    """Create database backup
    
    Creates a backup of the database and stores it in configured location.
    """
    try:
        settings = get_settings()
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "creating_backup"})
        
        # Create backup filename with timestamp
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        backup_filename = f"road_hazard_backup_{timestamp}.sql"
        
        # Run pg_dump to create backup
        backup_result = create_database_backup(backup_filename)
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "uploading_backup"})
        
        # Upload backup to cloud storage if configured
        if settings.S3_BUCKET_NAME:
            upload_result = upload_backup_to_storage(backup_filename)
        else:
            upload_result = {"uploaded": False, "reason": "S3 not configured"}
        
        # Update task progress
        self.update_state(state="PROCESSING", meta={"stage": "cleanup"})
        
        # Clean up local backup file if uploaded successfully
        if upload_result.get("uploaded"):
            cleanup_local_backup(backup_filename)
        
        result = {
            "success": True,
            "backup_filename": backup_filename,
            "backup_result": backup_result,
            "upload_result": upload_result,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        logger.info(
            "Database backup completed",
            backup_filename=backup_filename,
            backup_size=backup_result.get("size_mb"),
            uploaded=upload_result.get("uploaded")
        )
        
        return result
        
    except Exception as e:
        logger.error(f"Database backup failed: {e}")
        raise

# Helper functions (these would be implemented with actual database operations)

def cleanup_old_hazards(cutoff_date: datetime) -> int:
    """Clean up old resolved hazards"""
    # Simulate cleanup
    return 5

def cleanup_old_alerts(cutoff_date: datetime) -> int:
    """Clean up old alerts"""
    # Simulate cleanup
    return 10

def cleanup_old_logs(cutoff_date: datetime) -> int:
    """Clean up old application logs"""
    # Simulate cleanup
    return 20

def cleanup_expired_refresh_tokens(cutoff_date: datetime) -> int:
    """Clean up expired refresh tokens"""
    # Simulate cleanup
    return 3

def cleanup_expired_password_reset_tokens(cutoff_date: datetime) -> int:
    """Clean up expired password reset tokens"""
    # Simulate cleanup
    return 2

def cleanup_expired_email_verification_tokens(cutoff_date: datetime) -> int:
    """Clean up expired email verification tokens"""
    # Simulate cleanup
    return 1

def find_stale_hazards(stale_threshold: datetime) -> List[Dict[str, Any]]:
    """Find stale hazards that need attention"""
    # Simulate finding stale hazards
    return [
        {"id": 1, "hazard_type": "pothole", "last_verification": stale_threshold - timedelta(days=10)},
        {"id": 2, "hazard_type": "debris", "last_verification": stale_threshold - timedelta(days=8)}
    ]

def should_auto_resolve_hazard(hazard: Dict[str, Any]) -> bool:
    """Determine if hazard should be auto-resolved"""
    # Simulate logic - auto-resolve if no verification in 14 days
    return False

def resolve_hazard(hazard_id: int, reason: str):
    """Resolve a hazard"""
    # Simulate resolution
    pass

def mark_hazard_for_review(hazard_id: int):
    """Mark hazard for review"""
    # Simulate marking for review
    pass

def run_database_vacuum_analyze() -> Dict[str, Any]:
    """Run VACUUM and ANALYZE on database"""
    # Simulate vacuum/analyze
    return {"status": "completed", "tables_processed": 5}

def maintain_database_indexes() -> Dict[str, Any]:
    """Maintain database indexes"""
    # Simulate index maintenance
    return {"status": "completed", "indexes_checked": 10, "indexes_rebuilt": 2}

def update_table_statistics() -> Dict[str, Any]:
    """Update table statistics"""
    # Simulate statistics update
    return {"status": "completed", "tables_updated": 5}

def check_database_health() -> Dict[str, Any]:
    """Check database health"""
    # Simulate health check
    return {"status": "healthy", "connection_time_ms": 5, "active_connections": 8}

def check_redis_health() -> Dict[str, Any]:
    """Check Redis health"""
    # Simulate health check
    return {"status": "healthy", "response_time_ms": 2, "memory_usage_mb": 50}

def check_disk_space() -> Dict[str, Any]:
    """Check disk space"""
    # Simulate disk check
    return {"status": "healthy", "total_gb": 100, "used_gb": 45, "free_gb": 55}

def check_memory_usage() -> Dict[str, Any]:
    """Check memory usage"""
    # Simulate memory check
    return {"status": "healthy", "total_gb": 16, "used_gb": 8, "free_gb": 8}

def check_service_status() -> Dict[str, Any]:
    """Check service status"""
    # Simulate service check
    return {
        "api": "running",
        "websocket": "running", 
        "celery_worker": "running",
        "celery_beat": "running"
    }

def create_database_backup(backup_filename: str) -> Dict[str, Any]:
    """Create database backup"""
    # Simulate backup creation
    return {"status": "completed", "size_mb": 25.5}

def upload_backup_to_storage(backup_filename: str) -> Dict[str, Any]:
    """Upload backup to cloud storage"""
    # Simulate upload
    return {"uploaded": True, "location": f"s3://backups/{backup_filename}"}

def cleanup_local_backup(backup_filename: str):
    """Clean up local backup file"""
    # Simulate cleanup
    pass

# Export tasks
__all__ = [
    "cleanup_old_data",
    "check_stale_hazards",
    "cleanup_expired_tokens",
    "optimize_database",
    "system_health_check",
    "backup_database"
]
