"""
VisionBox Tests - Worker Task Tests

Tests for Celery background tasks.
"""

import pytest


# =============================================================================
# CELERY APP TESTS
# =============================================================================

@pytest.mark.workers
@pytest.mark.unit
class TestCeleryApp:
    """Tests for Celery app configuration."""
    
    def test_celery_app_exists(self):
        """Test that Celery app is configured."""
        from visionbox.workers.celery_app import celery_app
        
        assert celery_app is not None
        assert celery_app.main == "visionbox"
    
    def test_task_queues_configured(self):
        """Test that task queues are configured."""
        from visionbox.workers.celery_app import get_celery_config
        
        config = get_celery_config()
        
        assert "task_queues" in config
        assert len(config["task_queues"]) >= 4  # default, models, inference, analytics
    
    def test_beat_schedule_configured(self):
        """Test that beat schedule is configured."""
        from visionbox.workers.celery_app import get_celery_config
        
        config = get_celery_config()
        
        assert "beat_schedule" in config
        assert "aggregate-hourly-analytics" in config["beat_schedule"]


# =============================================================================
# MODEL TASK TESTS
# =============================================================================

@pytest.mark.workers
@pytest.mark.unit
class TestModelTasks:
    """Tests for model management tasks."""
    
    def test_download_model_task_registered(self):
        """Test that download_model task is registered."""
        from visionbox.workers.tasks.model_tasks import download_model
        
        assert download_model is not None
        assert download_model.name == "model_tasks.download_model"
    
    def test_build_engine_task_registered(self):
        """Test that build_tensorrt_engine task is registered."""
        from visionbox.workers.tasks.model_tasks import build_tensorrt_engine
        
        assert build_tensorrt_engine is not None
        assert build_tensorrt_engine.name == "model_tasks.build_tensorrt_engine"
    
    def test_health_check_task_registered(self):
        """Test that health_check task is registered."""
        from visionbox.workers.tasks.model_tasks import health_check
        
        assert health_check is not None
        
        # Run synchronously
        result = health_check()
        assert result["status"] == "healthy"


# =============================================================================
# INFERENCE TASK TESTS
# =============================================================================

@pytest.mark.workers
@pytest.mark.unit
class TestInferenceTasks:
    """Tests for inference tasks."""
    
    def test_batch_detect_task_registered(self):
        """Test that batch_detect task is registered."""
        from visionbox.workers.tasks.inference_tasks import batch_detect
        
        assert batch_detect is not None
        assert batch_detect.name == "inference_tasks.batch_detect"
    
    def test_batch_embed_task_registered(self):
        """Test that batch_embed task is registered."""
        from visionbox.workers.tasks.inference_tasks import batch_embed
        
        assert batch_embed is not None
        assert batch_embed.name == "inference_tasks.batch_embed"
    
    def test_process_video_task_registered(self):
        """Test that process_video task is registered."""
        from visionbox.workers.tasks.inference_tasks import process_video
        
        assert process_video is not None
        assert process_video.name == "inference_tasks.process_video"


# =============================================================================
# ANALYTICS TASK TESTS
# =============================================================================

@pytest.mark.workers
@pytest.mark.unit
class TestAnalyticsTasks:
    """Tests for analytics tasks."""
    
    def test_aggregate_hourly_task_registered(self):
        """Test that aggregate_hourly task is registered."""
        from visionbox.workers.tasks.analytics_tasks import aggregate_hourly
        
        assert aggregate_hourly is not None
        assert aggregate_hourly.name == "analytics_tasks.aggregate_hourly"
    
    def test_cleanup_old_events_task_registered(self):
        """Test that cleanup_old_events task is registered."""
        from visionbox.workers.tasks.analytics_tasks import cleanup_old_events
        
        assert cleanup_old_events is not None
        assert cleanup_old_events.name == "analytics_tasks.cleanup_old_events"
    
    def test_generate_report_task_registered(self):
        """Test that generate_report task is registered."""
        from visionbox.workers.tasks.analytics_tasks import generate_report
        
        assert generate_report is not None
        assert generate_report.name == "analytics_tasks.generate_report"
    
    def test_export_data_task_registered(self):
        """Test that export_data task is registered."""
        from visionbox.workers.tasks.analytics_tasks import export_data
        
        assert export_data is not None
        assert export_data.name == "analytics_tasks.export_data"
