"""
VisionBox Pipeline Runner

Main orchestrator for running inference pipelines.
Handles lifecycle management, stage scheduling, and resource allocation.
"""

import asyncio
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Any, Callable
from concurrent.futures import ThreadPoolExecutor
import threading
import queue
import structlog

from visionbox.db import (
    Pipeline, PipelineStage, PipelineStatus,
    DatabaseSession
)
from visionbox.core import get_settings

from .frame_source import FrameSource, Frame
from .stage import StageExecutor, StageResult
from .offload import OffloadManager

logger = structlog.get_logger(__name__)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class PipelineMetrics:
    """Runtime metrics for a pipeline."""
    frames_processed: int = 0
    frames_dropped: int = 0
    total_latency_ms: float = 0.0
    min_latency_ms: float = float('inf')
    max_latency_ms: float = 0.0
    errors: int = 0
    start_time: Optional[datetime] = None
    
    @property
    def avg_latency_ms(self) -> float:
        if self.frames_processed == 0:
            return 0.0
        return self.total_latency_ms / self.frames_processed
    
    @property
    def fps(self) -> float:
        if not self.start_time:
            return 0.0
        elapsed = (datetime.utcnow() - self.start_time).total_seconds()
        if elapsed == 0:
            return 0.0
        return self.frames_processed / elapsed


@dataclass
class PipelineContext:
    """Context passed through pipeline stages."""
    pipeline_id: str
    frame: Frame
    results: Dict[str, StageResult] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    start_time: float = field(default_factory=time.time)
    
    @property
    def latency_ms(self) -> float:
        return (time.time() - self.start_time) * 1000


# =============================================================================
# PIPELINE RUNNER
# =============================================================================

class PipelineRunner:
    """
    Main pipeline orchestrator.
    
    Manages the lifecycle of a pipeline:
    - Initializes frame sources and stage executors
    - Schedules stage execution based on DAG dependencies
    - Handles parallel stage execution
    - Manages cloud offloading
    - Collects metrics and handles errors
    """
    
    def __init__(self, pipeline_id: str):
        self.pipeline_id = pipeline_id
        self.pipeline: Optional[Pipeline] = None
        self.settings = get_settings()
        
        # Components
        self.frame_source: Optional[FrameSource] = None
        self.stage_executors: Dict[str, StageExecutor] = {}
        self.offload_manager: Optional[OffloadManager] = None
        
        # Runtime state
        self._running = False
        self._stop_event = threading.Event()
        self._executor = ThreadPoolExecutor(max_workers=4)
        self._metrics = PipelineMetrics()
        
        # Stage execution order (topologically sorted)
        self._execution_order: List[List[str]] = []  # List of parallel groups
        
        # Callbacks
        self._on_result: Optional[Callable[[PipelineContext], None]] = None
        self._on_error: Optional[Callable[[Exception, PipelineContext], None]] = None
        
        logger.info("PipelineRunner created", pipeline_id=pipeline_id)
    
    def load(self) -> bool:
        """Load pipeline configuration from database."""
        with DatabaseSession() as session:
            self.pipeline = session.query(Pipeline).filter(
                (Pipeline.id == self.pipeline_id) | 
                (Pipeline.name == self.pipeline_id)
            ).first()
            
            if not self.pipeline:
                logger.error("Pipeline not found", pipeline_id=self.pipeline_id)
                return False
            
            # Build execution order from stages
            self._build_execution_order()
            
            # Initialize frame source
            input_config = self.pipeline.input_config or {}
            self.frame_source = FrameSource(
                source_type=input_config.get("type", "rtsp"),
                uri=input_config.get("uri"),
                camera_id=input_config.get("camera_id"),
                fps=input_config.get("fps", 15),
                resolution=input_config.get("resolution"),
            )
            
            # Initialize stage executors
            for stage in self.pipeline.stages:
                executor = StageExecutor(
                    stage_id=stage.id,
                    stage_name=stage.name,
                    model_id=stage.model_id,
                    config=stage.model_config or {},
                    device=stage.edge_device or "cuda:0",
                    engine=stage.edge_engine.value if stage.edge_engine else "tensorrt",
                    precision=stage.edge_precision.value if stage.edge_precision else "fp16",
                )
                self.stage_executors[stage.name] = executor
            
            # Initialize offload manager
            self.offload_manager = OffloadManager(
                enabled=self.settings.cloud.enabled,
                provider=self.settings.cloud.provider,
            )
            
            logger.info(
                "Pipeline loaded",
                pipeline_id=self.pipeline_id,
                stages=len(self.stage_executors),
                execution_groups=len(self._execution_order),
            )
            
            return True
    
    def _build_execution_order(self):
        """Build topologically sorted execution order respecting dependencies."""
        if not self.pipeline:
            return
        
        stages = {s.name: s for s in self.pipeline.stages}
        
        # Build dependency graph
        in_degree = {name: 0 for name in stages}
        dependents = {name: [] for name in stages}
        
        for stage in self.pipeline.stages:
            deps = stage.depends_on or []
            for dep in deps:
                if dep in stages:
                    in_degree[stage.name] += 1
                    dependents[dep].append(stage.name)
        
        # Topological sort with level grouping
        self._execution_order = []
        ready = [name for name, degree in in_degree.items() if degree == 0]
        
        while ready:
            # Group stages that can run in parallel
            parallel_group = []
            for name in ready:
                stage = stages[name]
                # Stages with same parallel_group run together
                parallel_group.append(name)
            
            self._execution_order.append(parallel_group)
            
            next_ready = []
            for name in ready:
                for dependent in dependents[name]:
                    in_degree[dependent] -= 1
                    if in_degree[dependent] == 0:
                        next_ready.append(dependent)
            
            ready = next_ready
        
        logger.debug(
            "Execution order built",
            order=self._execution_order,
        )
    
    async def start(self) -> bool:
        """Start the pipeline."""
        if self._running:
            logger.warning("Pipeline already running", pipeline_id=self.pipeline_id)
            return False
        
        if not self.pipeline:
            if not self.load():
                return False
        
        # Initialize all components
        await self._initialize_components()
        
        self._running = True
        self._stop_event.clear()
        self._metrics = PipelineMetrics(start_time=datetime.utcnow())
        
        # Update database status
        self._update_status(PipelineStatus.RUNNING)
        
        # Start processing loop
        asyncio.create_task(self._processing_loop())
        
        logger.info("Pipeline started", pipeline_id=self.pipeline_id)
        return True
    
    async def stop(self, graceful: bool = True, timeout: float = 30.0) -> bool:
        """Stop the pipeline."""
        if not self._running:
            return True
        
        logger.info(
            "Stopping pipeline",
            pipeline_id=self.pipeline_id,
            graceful=graceful,
        )
        
        self._stop_event.set()
        
        if graceful:
            # Wait for current frame to complete
            await asyncio.sleep(min(timeout, 5.0))
        
        self._running = False
        
        # Cleanup components
        await self._cleanup_components()
        
        # Update database status
        self._update_status(PipelineStatus.STOPPED)
        
        logger.info("Pipeline stopped", pipeline_id=self.pipeline_id)
        return True
    
    async def _initialize_components(self):
        """Initialize all pipeline components."""
        # Start frame source
        if self.frame_source:
            await self.frame_source.start()
        
        # Load models for each stage
        for name, executor in self.stage_executors.items():
            try:
                await executor.load()
                logger.info(f"Stage {name} loaded")
            except Exception as e:
                logger.error(f"Failed to load stage {name}", error=str(e))
                raise
    
    async def _cleanup_components(self):
        """Cleanup all pipeline components."""
        if self.frame_source:
            await self.frame_source.stop()
        
        for executor in self.stage_executors.values():
            await executor.unload()
        
        self._executor.shutdown(wait=False)
    
    async def _processing_loop(self):
        """Main frame processing loop."""
        logger.info("Processing loop started", pipeline_id=self.pipeline_id)
        
        while self._running and not self._stop_event.is_set():
            try:
                # Get next frame
                frame = await self.frame_source.get_frame(timeout=1.0)
                
                if frame is None:
                    continue
                
                # Process frame through pipeline
                context = PipelineContext(
                    pipeline_id=self.pipeline_id,
                    frame=frame,
                )
                
                await self._process_frame(context)
                
                # Update metrics
                self._metrics.frames_processed += 1
                latency = context.latency_ms
                self._metrics.total_latency_ms += latency
                self._metrics.min_latency_ms = min(self._metrics.min_latency_ms, latency)
                self._metrics.max_latency_ms = max(self._metrics.max_latency_ms, latency)
                
                # Broadcast to WebSocket clients
                await self._broadcast_results(context)
                
                # Callback
                if self._on_result:
                    self._on_result(context)
                    
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                self._metrics.errors += 1
                logger.error("Frame processing error", error=str(e))
                
                if self._on_error:
                    self._on_error(e, context)
        
        logger.info("Processing loop ended", pipeline_id=self.pipeline_id)
    
    async def _broadcast_results(self, context: PipelineContext):
        """Broadcast frame and results to WebSocket clients."""
        try:
            from visionbox.websocket import (
                broadcast_frame,
                broadcast_inference_result,
            )
            import cv2
            
            frame = context.frame
            
            # Encode frame as JPEG for streaming
            _, buffer = cv2.imencode('.jpg', frame.data, [cv2.IMWRITE_JPEG_QUALITY, 70])
            
            # Broadcast frame
            await broadcast_frame(
                pipeline_id=self.pipeline_id,
                camera_id=frame.camera_id or "",
                frame_id=frame.frame_id,
                image_data=buffer.tobytes(),
                width=frame.width,
                height=frame.height,
                fps=self._metrics.fps,
            )
            
            # Broadcast inference results
            stages = []
            for stage_name, result in context.results.items():
                stage_data = {
                    "name": stage_name,
                    "latency_ms": result.latency_ms,
                    "executed_on": result.executed_on,
                }
                
                if result.detections:
                    stage_data["detections"] = [
                        {
                            "bbox": d.bbox,
                            "class_name": d.class_name,
                            "confidence": d.confidence,
                        }
                        for d in result.detections
                    ]
                
                if result.tracks:
                    stage_data["tracks"] = [
                        {
                            "track_id": t.track_id,
                            "bbox": t.bbox,
                            "class_name": t.class_name,
                        }
                        for t in result.tracks
                    ]
                
                if result.reasoning_output:
                    stage_data["reasoning"] = result.reasoning_output
                
                stages.append(stage_data)
            
            await broadcast_inference_result(
                pipeline_id=self.pipeline_id,
                frame_id=frame.frame_id,
                stages=stages,
                total_latency_ms=context.latency_ms,
            )
            
        except ImportError:
            pass  # WebSocket module not available
        except Exception as e:
            logger.warning(f"WebSocket broadcast error: {e}")
    
    async def _process_frame(self, context: PipelineContext):
        """Process a single frame through all stages."""
        for parallel_group in self._execution_order:
            if len(parallel_group) == 1:
                # Single stage, run directly
                stage_name = parallel_group[0]
                result = await self._execute_stage(stage_name, context)
                context.results[stage_name] = result
            else:
                # Multiple stages, run in parallel
                tasks = [
                    self._execute_stage(name, context)
                    for name in parallel_group
                ]
                results = await asyncio.gather(*tasks, return_exceptions=True)
                
                for name, result in zip(parallel_group, results):
                    if isinstance(result, Exception):
                        logger.error(f"Stage {name} failed", error=str(result))
                        context.results[name] = StageResult(
                            stage_name=name,
                            success=False,
                            error=str(result),
                        )
                    else:
                        context.results[name] = result
    
    async def _execute_stage(self, stage_name: str, context: PipelineContext) -> StageResult:
        """Execute a single stage with optional cloud offload."""
        executor = self.stage_executors.get(stage_name)
        if not executor:
            return StageResult(
                stage_name=stage_name,
                success=False,
                error=f"Stage executor not found: {stage_name}"
            )
        
        # Check if should offload to cloud
        stage = next(
            (s for s in self.pipeline.stages if s.name == stage_name),
            None
        )
        
        should_offload = (
            stage and 
            stage.cloud_offload_enabled and 
            self.offload_manager and
            self.offload_manager.should_offload(stage_name, self._metrics)
        )
        
        if should_offload:
            return await self.offload_manager.execute(
                stage_name=stage_name,
                frame=context.frame,
                previous_results=context.results,
            )
        else:
            return await executor.execute(
                frame=context.frame,
                previous_results=context.results,
            )
    
    def _update_status(self, status: PipelineStatus):
        """Update pipeline status in database."""
        with DatabaseSession() as session:
            pipeline = session.query(Pipeline).filter(
                Pipeline.id == self.pipeline_id
            ).first()
            
            if pipeline:
                pipeline.status = status
                if status == PipelineStatus.RUNNING:
                    pipeline.started_at = datetime.utcnow()
                elif status == PipelineStatus.STOPPED:
                    pipeline.stopped_at = datetime.utcnow()
                    pipeline.frames_processed = self._metrics.frames_processed
                
                session.commit()
    
    @property
    def metrics(self) -> PipelineMetrics:
        """Get current pipeline metrics."""
        return self._metrics
    
    @property
    def is_running(self) -> bool:
        """Check if pipeline is running."""
        return self._running
    
    def on_result(self, callback: Callable[[PipelineContext], None]):
        """Register callback for pipeline results."""
        self._on_result = callback
    
    def on_error(self, callback: Callable[[Exception, PipelineContext], None]):
        """Register callback for errors."""
        self._on_error = callback


# =============================================================================
# PIPELINE MANAGER (Singleton)
# =============================================================================

class PipelineManager:
    """
    Singleton manager for all running pipelines.
    
    Provides centralized control over pipeline lifecycle.
    """
    
    _instance: Optional['PipelineManager'] = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._runners: Dict[str, PipelineRunner] = {}
        return cls._instance
    
    async def start_pipeline(self, pipeline_id: str) -> bool:
        """Start a pipeline."""
        if pipeline_id in self._runners:
            runner = self._runners[pipeline_id]
            if runner.is_running:
                return True
        
        runner = PipelineRunner(pipeline_id)
        if await runner.start():
            self._runners[pipeline_id] = runner
            return True
        return False
    
    async def stop_pipeline(self, pipeline_id: str, graceful: bool = True) -> bool:
        """Stop a pipeline."""
        if pipeline_id not in self._runners:
            return True
        
        runner = self._runners[pipeline_id]
        result = await runner.stop(graceful=graceful)
        
        if result:
            del self._runners[pipeline_id]
        
        return result
    
    def get_runner(self, pipeline_id: str) -> Optional[PipelineRunner]:
        """Get a pipeline runner."""
        return self._runners.get(pipeline_id)
    
    def get_all_runners(self) -> Dict[str, PipelineRunner]:
        """Get all pipeline runners."""
        return self._runners.copy()
    
    async def stop_all(self):
        """Stop all running pipelines."""
        for pipeline_id in list(self._runners.keys()):
            await self.stop_pipeline(pipeline_id)


# Global instance
pipeline_manager = PipelineManager()
