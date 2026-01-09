"""
VisionBox Workers - Celery Application

Celery app configuration with Redis broker.
"""

import os
from celery import Celery
from kombu import Queue
import structlog

logger = structlog.get_logger(__name__)


def get_celery_config():
    """Get Celery configuration from environment."""
    return {
        # Broker (Redis)
        "broker_url": os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0"),
        "result_backend": os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/0"),
        
        # Serialization
        "task_serializer": "json",
        "result_serializer": "json",
        "accept_content": ["json"],
        
        # Time
        "timezone": "UTC",
        "enable_utc": True,
        
        # Task behavior
        "task_track_started": True,
        "task_acks_late": True,
        "worker_prefetch_multiplier": 1,
        
        # Result expiration (24 hours)
        "result_expires": 86400,
        
        # Task routes
        "task_routes": {
            "visionbox.workers.tasks.model_tasks.*": {"queue": "models"},
            "visionbox.workers.tasks.inference_tasks.*": {"queue": "inference"},
            "visionbox.workers.tasks.analytics_tasks.*": {"queue": "analytics"},
        },
        
        # Queues
        "task_queues": (
            Queue("default", routing_key="default"),
            Queue("models", routing_key="models"),
            Queue("inference", routing_key="inference"),
            Queue("analytics", routing_key="analytics"),
        ),
        
        # Default queue
        "task_default_queue": "default",
        
        # Retry settings
        "task_default_retry_delay": 60,
        "task_max_retries": 3,
        
        # Beat scheduler (for periodic tasks)
        "beat_schedule": {
            "aggregate-hourly-analytics": {
                "task": "visionbox.workers.tasks.analytics_tasks.aggregate_hourly",
                "schedule": 3600.0,  # Every hour
            },
            "cleanup-old-events": {
                "task": "visionbox.workers.tasks.analytics_tasks.cleanup_old_events",
                "schedule": 86400.0,  # Daily
            },
            "health-check": {
                "task": "visionbox.workers.tasks.model_tasks.health_check",
                "schedule": 300.0,  # Every 5 minutes
            },
        },
    }


# Create Celery app
celery_app = Celery("visionbox")

# Load configuration
celery_app.config_from_object(get_celery_config())

# Auto-discover tasks
celery_app.autodiscover_tasks([
    "visionbox.workers.tasks.model_tasks",
    "visionbox.workers.tasks.inference_tasks",
    "visionbox.workers.tasks.analytics_tasks",
])

logger.info("Celery app configured")


# =============================================================================
# TASK BASE CLASS
# =============================================================================

class VisionBoxTask(celery_app.Task):
    """Base task class with common functionality."""
    
    abstract = True
    
    def on_failure(self, exc, task_id, args, kwargs, einfo):
        """Called when task fails."""
        logger.error(
            "Task failed",
            task_id=task_id,
            task_name=self.name,
            error=str(exc),
        )
    
    def on_success(self, retval, task_id, args, kwargs):
        """Called when task succeeds."""
        logger.info(
            "Task completed",
            task_id=task_id,
            task_name=self.name,
        )
    
    def on_retry(self, exc, task_id, args, kwargs, einfo):
        """Called when task is retried."""
        logger.warning(
            "Task retrying",
            task_id=task_id,
            task_name=self.name,
            error=str(exc),
        )


# Make base available
celery_app.Task = VisionBoxTask
