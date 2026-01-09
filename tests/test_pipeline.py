"""
VisionBox Tests - Pipeline Tests

Tests for pipeline runner, stage executor, and frame source.
"""

import pytest
import asyncio
import numpy as np


# =============================================================================
# FRAME SOURCE TESTS
# =============================================================================

@pytest.mark.pipeline
@pytest.mark.unit
class TestFrameSource:
    """Tests for the frame source component."""
    
    @pytest.mark.asyncio
    async def test_frame_creation(self):
        """Test creating a frame."""
        from visionbox.pipeline.frame_source import Frame
        
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        frame = Frame(
            frame_id="frame-001",
            data=image,
            width=640,
            height=480,
        )
        
        assert frame.frame_id == "frame-001"
        assert frame.width == 640
        assert frame.height == 480
        assert frame.data.shape == (480, 640, 3)
    
    @pytest.mark.asyncio
    async def test_test_source(self):
        """Test the test frame source."""
        from visionbox.pipeline.frame_source import FrameSource
        
        source = FrameSource(
            source_type="test",
            fps=30,
            resolution=(640, 480),
        )
        
        await source.start()
        
        # Get a frame
        frame = await source.get_frame(timeout=1.0)
        assert frame is not None
        assert frame.width == 640
        assert frame.height == 480
        
        await source.stop()


# =============================================================================
# STAGE EXECUTOR TESTS
# =============================================================================

@pytest.mark.pipeline
@pytest.mark.unit
class TestStageExecutor:
    """Tests for the stage executor component."""
    
    @pytest.mark.asyncio
    async def test_stage_executor_creation(self):
        """Test creating a stage executor."""
        from visionbox.pipeline.stage import StageExecutor
        
        executor = StageExecutor(
            stage_id="stage-001",
            stage_name="detection",
            model_id="rf-detr",
            config={"confidence_threshold": 0.5},
            device="cuda:0",
            engine="tensorrt",
            precision="fp16",
        )
        
        assert executor.stage_name == "detection"
        assert executor.model_id == "rf-detr"
        assert not executor.is_loaded
    
    @pytest.mark.asyncio
    async def test_stage_executor_load_unload(self):
        """Test loading and unloading a stage executor."""
        from visionbox.pipeline.stage import StageExecutor
        
        executor = StageExecutor(
            stage_id="stage-002",
            stage_name="detection",
            model_id="test-model",
            config={},
        )
        
        # Load
        await executor.load()
        assert executor.is_loaded
        
        # Unload
        await executor.unload()
        assert not executor.is_loaded
    
    @pytest.mark.asyncio
    async def test_stage_executor_execute(self, sample_image):
        """Test executing a stage."""
        from visionbox.pipeline.stage import StageExecutor
        from visionbox.pipeline.frame_source import Frame
        
        executor = StageExecutor(
            stage_id="stage-003",
            stage_name="detection",
            model_id="test-model",
            config={},
        )
        
        await executor.load()
        
        frame = Frame(
            frame_id="frame-001",
            data=sample_image,
            width=sample_image.shape[1],
            height=sample_image.shape[0],
        )
        
        result = await executor.execute(frame=frame, previous_results={})
        
        assert result is not None
        assert result.stage_name == "detection"
        
        await executor.unload()


# =============================================================================
# PIPELINE RUNNER TESTS
# =============================================================================

@pytest.mark.pipeline
@pytest.mark.integration
class TestPipelineRunner:
    """Tests for the pipeline runner."""
    
    def test_pipeline_runner_creation(self):
        """Test creating a pipeline runner."""
        from visionbox.pipeline import PipelineRunner
        
        runner = PipelineRunner(pipeline_id="test-pipeline")
        
        assert runner.pipeline_id == "test-pipeline"
        assert not runner.is_running
    
    def test_pipeline_metrics(self):
        """Test pipeline metrics tracking."""
        from visionbox.pipeline.runner import PipelineMetrics
        from datetime import datetime
        
        metrics = PipelineMetrics()
        metrics.start_time = datetime.utcnow()
        metrics.frames_processed = 100
        metrics.total_latency_ms = 5000
        
        assert metrics.avg_latency_ms == 50.0
        assert metrics.fps > 0


# =============================================================================
# PIPELINE CONTEXT TESTS
# =============================================================================

@pytest.mark.pipeline
@pytest.mark.unit
class TestPipelineContext:
    """Tests for the pipeline context."""
    
    def test_context_creation(self, sample_image):
        """Test creating a pipeline context."""
        from visionbox.pipeline.runner import PipelineContext
        from visionbox.pipeline.frame_source import Frame
        
        frame = Frame(
            frame_id="frame-001",
            data=sample_image,
            width=sample_image.shape[1],
            height=sample_image.shape[0],
        )
        
        context = PipelineContext(
            pipeline_id="test-pipeline",
            frame=frame,
        )
        
        assert context.pipeline_id == "test-pipeline"
        assert context.frame.frame_id == "frame-001"
        assert len(context.results) == 0
    
    def test_context_latency(self, sample_image):
        """Test context latency tracking."""
        import time
        from visionbox.pipeline.runner import PipelineContext
        from visionbox.pipeline.frame_source import Frame
        
        frame = Frame(
            frame_id="frame-001",
            data=sample_image,
            width=640,
            height=480,
        )
        
        context = PipelineContext(
            pipeline_id="test-pipeline",
            frame=frame,
        )
        
        time.sleep(0.01)  # 10ms
        
        assert context.latency_ms >= 10
