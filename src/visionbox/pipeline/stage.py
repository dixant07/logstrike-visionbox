"""
VisionBox Stage Executor

Executes individual pipeline stages using configured inference engines.
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from abc import ABC, abstractmethod
import structlog

from .frame_source import Frame

logger = structlog.get_logger(__name__)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class Detection:
    """Object detection result."""
    bbox: List[float]  # [x1, y1, x2, y2] normalized
    class_name: str
    class_id: int
    confidence: float
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Track:
    """Object tracking result."""
    track_id: str
    class_name: str
    bbox: List[float]
    confidence: float
    age_frames: int = 0
    velocity: Optional[List[float]] = None
    state: str = "confirmed"


@dataclass
class StageResult:
    """Result from a pipeline stage."""
    stage_name: str
    success: bool = True
    error: Optional[str] = None
    latency_ms: float = 0.0
    executed_on: str = "edge"  # edge or cloud
    
    # Stage-specific outputs
    detections: List[Detection] = field(default_factory=list)
    tracks: List[Track] = field(default_factory=list)
    embeddings: Optional[List[List[float]]] = None
    reasoning_output: Optional[str] = None
    custom_output: Optional[Dict[str, Any]] = None


# =============================================================================
# INFERENCE ENGINE INTERFACE
# =============================================================================

class InferenceEngine(ABC):
    """Abstract base class for inference engines."""
    
    @abstractmethod
    async def load(self, model_path: str, **kwargs) -> bool:
        """Load model into memory."""
        pass
    
    @abstractmethod
    async def unload(self) -> bool:
        """Unload model from memory."""
        pass
    
    @abstractmethod
    async def infer(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Run inference."""
        pass
    
    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        pass


class MockInferenceEngine(InferenceEngine):
    """Mock inference engine for testing."""
    
    def __init__(self):
        self._loaded = False
        self._model_path = None
    
    async def load(self, model_path: str, **kwargs) -> bool:
        self._model_path = model_path
        self._loaded = True
        await asyncio.sleep(0.1)  # Simulate loading time
        return True
    
    async def unload(self) -> bool:
        self._loaded = False
        return True
    
    async def infer(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        await asyncio.sleep(0.01)  # Simulate inference time
        return {"mock_output": True}
    
    @property
    def is_loaded(self) -> bool:
        return self._loaded


# =============================================================================
# STAGE EXECUTOR
# =============================================================================

class StageExecutor:
    """
    Executes a single pipeline stage.
    
    Wraps an inference engine and handles:
    - Model loading/unloading
    - Input preprocessing
    - Output postprocessing
    - Metrics collection
    """
    
    def __init__(
        self,
        stage_id: str,
        stage_name: str,
        model_id: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        device: str = "cuda:0",
        engine: str = "tensorrt",
        precision: str = "fp16",
    ):
        self.stage_id = stage_id
        self.stage_name = stage_name
        self.model_id = model_id
        self.config = config or {}
        self.device = device
        self.engine_type = engine
        self.precision = precision
        
        # Inference engine (to be initialized)
        self._engine: Optional[InferenceEngine] = None
        self._loaded = False
        
        # Metrics
        self.requests_processed = 0
        self.total_latency_ms = 0.0
        
        logger.debug(
            "StageExecutor created",
            stage_name=stage_name,
            model_id=model_id,
            device=device,
        )
    
    async def load(self) -> bool:
        """Load the model and initialize engine."""
        if self._loaded:
            return True
        
        try:
            # Create appropriate engine based on type
            self._engine = self._create_engine()
            
            # Load model
            model_path = self._get_model_path()
            await self._engine.load(
                model_path,
                device=self.device,
                precision=self.precision,
            )
            
            self._loaded = True
            logger.info(
                "Stage loaded",
                stage_name=self.stage_name,
                model_id=self.model_id,
            )
            return True
            
        except Exception as e:
            logger.error(
                "Failed to load stage",
                stage_name=self.stage_name,
                error=str(e),
            )
            return False
    
    async def unload(self) -> bool:
        """Unload the model and cleanup."""
        if not self._loaded:
            return True
        
        if self._engine:
            await self._engine.unload()
        
        self._loaded = False
        logger.info("Stage unloaded", stage_name=self.stage_name)
        return True
    
    async def execute(
        self,
        frame: Frame,
        previous_results: Dict[str, 'StageResult'],
    ) -> StageResult:
        """Execute the stage on a frame."""
        if not self._loaded:
            return StageResult(
                stage_name=self.stage_name,
                success=False,
                error="Stage not loaded",
            )
        
        start_time = time.time()
        
        try:
            # Prepare inputs
            inputs = self._prepare_inputs(frame, previous_results)
            
            # Run inference
            outputs = await self._engine.infer(inputs)
            
            # Process outputs
            result = self._process_outputs(outputs)
            result.latency_ms = (time.time() - start_time) * 1000
            
            # Update metrics
            self.requests_processed += 1
            self.total_latency_ms += result.latency_ms
            
            return result
            
        except Exception as e:
            logger.error(
                "Stage execution failed",
                stage_name=self.stage_name,
                error=str(e),
            )
            return StageResult(
                stage_name=self.stage_name,
                success=False,
                error=str(e),
                latency_ms=(time.time() - start_time) * 1000,
            )
    
    def _create_engine(self) -> InferenceEngine:
        """Create the appropriate inference engine."""
        try:
            from visionbox.inference import model_manager
            
            # Check if model is already registered
            if self.model_id and self.model_id in model_manager.registered_models:
                return None  # Will use model_manager.infer() directly
            
            # Create engine based on type
            from visionbox.inference import TensorRTEngine, ONNXEngine, LlamaCppEngine
            from visionbox.inference.base import ModelConfig, EngineType, Precision
            
            precision_map = {
                "fp32": Precision.FP32,
                "fp16": Precision.FP16,
                "int8": Precision.INT8,
                "q4_k_m": Precision.Q4_K_M,
            }
            
            config = ModelConfig(
                model_id=self.model_id or self.stage_name,
                model_path=self._get_model_path(),
                engine_type=EngineType(self.engine_type) if self.engine_type in ["tensorrt", "onnx"] else EngineType.TENSORRT,
                precision=precision_map.get(self.precision, Precision.FP16),
                device=self.device,
                extra_config=self.config,
            )
            
            if self.engine_type == "tensorrt":
                return TensorRTEngine(config)
            elif self.engine_type == "onnx":
                return ONNXEngine(config)
            elif self.engine_type == "llama.cpp":
                return LlamaCppEngine(config)
            else:
                return TensorRTEngine(config)
                
        except ImportError:
            logger.warning("Inference engines not available, using mock")
            return MockInferenceEngine()
    
    def _get_model_path(self) -> str:
        """Get the model file path."""
        from visionbox.core import get_settings
        settings = get_settings()
        
        # TODO: Look up actual model path from database
        if self.engine_type == "tensorrt":
            return str(settings.inference.engines_dir / f"{self.model_id}.engine")
        else:
            return str(settings.inference.models_dir / f"{self.model_id}.onnx")
    
    def _prepare_inputs(
        self,
        frame: Frame,
        previous_results: Dict[str, StageResult],
    ) -> Dict[str, Any]:
        """Prepare inputs for inference."""
        inputs = {
            "image": frame.data,
            "frame_id": frame.frame_id,
            "timestamp": frame.timestamp,
        }
        
        # Add results from previous stages
        if "object_detection" in previous_results:
            det_result = previous_results["object_detection"]
            inputs["detections"] = det_result.detections
        
        if "object_tracking" in previous_results:
            track_result = previous_results["object_tracking"]
            inputs["tracks"] = track_result.tracks
        
        # Add stage-specific config
        inputs.update(self.config)
        
        return inputs
    
    def _process_outputs(self, outputs: Dict[str, Any]) -> StageResult:
        """Process inference outputs into StageResult."""
        result = StageResult(
            stage_name=self.stage_name,
            success=True,
            executed_on="edge",
        )
        
        # Parse based on stage type
        if self.model_id and "detr" in self.model_id.lower():
            # Detection model
            result.detections = self._parse_detections(outputs)
        
        elif self.model_id and "sam" in self.model_id.lower():
            # Tracking model
            result.tracks = self._parse_tracks(outputs)
        
        elif self.model_id and "siglip" in self.model_id.lower():
            # Embedding model
            result.embeddings = outputs.get("embeddings", [])
        
        elif self.model_id and "vlm" in self.model_id.lower():
            # Vision-language model
            result.reasoning_output = outputs.get("text", "")
        
        else:
            # Custom/unknown
            result.custom_output = outputs
        
        return result
    
    def _parse_detections(self, outputs: Dict[str, Any]) -> List[Detection]:
        """Parse detection outputs."""
        detections = []
        
        boxes = outputs.get("boxes", [])
        scores = outputs.get("scores", [])
        labels = outputs.get("labels", [])
        class_names = outputs.get("class_names", [])
        
        for i in range(len(boxes)):
            detections.append(Detection(
                bbox=boxes[i] if i < len(boxes) else [0, 0, 0, 0],
                class_id=labels[i] if i < len(labels) else 0,
                class_name=class_names[i] if i < len(class_names) else f"class_{labels[i] if i < len(labels) else 0}",
                confidence=scores[i] if i < len(scores) else 0.0,
            ))
        
        return detections
    
    def _parse_tracks(self, outputs: Dict[str, Any]) -> List[Track]:
        """Parse tracking outputs."""
        tracks = []
        
        for track_data in outputs.get("tracks", []):
            tracks.append(Track(
                track_id=track_data.get("id", ""),
                class_name=track_data.get("class_name", ""),
                bbox=track_data.get("bbox", [0, 0, 0, 0]),
                confidence=track_data.get("confidence", 0.0),
                age_frames=track_data.get("age", 0),
                velocity=track_data.get("velocity"),
                state=track_data.get("state", "confirmed"),
            ))
        
        return tracks
    
    @property
    def avg_latency_ms(self) -> float:
        """Get average latency."""
        if self.requests_processed == 0:
            return 0.0
        return self.total_latency_ms / self.requests_processed
    
    @property
    def is_loaded(self) -> bool:
        """Check if stage is loaded."""
        return self._loaded
