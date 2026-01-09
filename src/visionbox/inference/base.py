"""
VisionBox Inference - Base Classes

Abstract base classes and common data structures for inference engines.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum
import numpy as np


class EngineType(str, Enum):
    """Supported inference engine types."""
    TENSORRT = "tensorrt"
    ONNX = "onnx"
    PYTORCH = "pytorch"
    LLAMACPP = "llama.cpp"


class Precision(str, Enum):
    """Supported precision modes."""
    FP32 = "fp32"
    FP16 = "fp16"
    INT8 = "int8"
    Q4_K_M = "q4_k_m"  # llama.cpp quantization


@dataclass
class InferenceResult:
    """Generic inference result container."""
    success: bool = True
    error: Optional[str] = None
    latency_ms: float = 0.0
    
    # Detection outputs
    boxes: Optional[np.ndarray] = None  # [N, 4] normalized xyxy
    scores: Optional[np.ndarray] = None  # [N]
    labels: Optional[np.ndarray] = None  # [N]
    class_names: Optional[List[str]] = None
    
    # Tracking outputs
    tracks: Optional[List[Dict[str, Any]]] = None
    masks: Optional[np.ndarray] = None  # [N, H, W] binary masks
    
    # Embedding outputs
    embeddings: Optional[np.ndarray] = None  # [N, D]
    
    # VLM outputs
    text: Optional[str] = None
    tokens_used: int = 0
    
    # Raw outputs
    raw: Optional[Dict[str, Any]] = None


@dataclass
class ModelConfig:
    """Model configuration."""
    model_id: str
    model_path: str
    engine_type: EngineType
    precision: Precision = Precision.FP16
    device: str = "cuda:0"
    
    # Input spec
    input_names: List[str] = field(default_factory=lambda: ["input"])
    input_shapes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    
    # Output spec
    output_names: List[str] = field(default_factory=lambda: ["output"])
    
    # Runtime options
    max_batch_size: int = 1
    workspace_mb: int = 4096
    
    # Model-specific config
    extra_config: Dict[str, Any] = field(default_factory=dict)


class InferenceEngine(ABC):
    """
    Abstract base class for inference engines.
    
    All inference engines must implement:
    - load(): Load model into memory
    - unload(): Release resources
    - infer(): Run inference
    """
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self._loaded = False
    
    @abstractmethod
    async def load(self) -> bool:
        """
        Load model into memory.
        
        Returns:
            True if successful, False otherwise.
        """
        pass
    
    @abstractmethod
    async def unload(self) -> bool:
        """
        Unload model and release resources.
        
        Returns:
            True if successful, False otherwise.
        """
        pass
    
    @abstractmethod
    async def infer(self, inputs: Dict[str, Any]) -> InferenceResult:
        """
        Run inference on inputs.
        
        Args:
            inputs: Dictionary of input tensors/images
        
        Returns:
            InferenceResult with outputs
        """
        pass
    
    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._loaded
    
    @property
    def model_id(self) -> str:
        """Get model ID."""
        return self.config.model_id
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Default image preprocessing.
        Override in subclass for model-specific preprocessing.
        
        Args:
            image: BGR image [H, W, C]
        
        Returns:
            Preprocessed tensor [1, C, H, W] or [1, H, W, C]
        """
        import cv2
        
        # Get target size from config or default
        target_size = self.config.extra_config.get("input_size", (640, 640))
        
        # Resize
        if image.shape[:2] != target_size:
            image = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
        
        # BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Normalize to 0-1
        image = image.astype(np.float32) / 255.0
        
        # HWC to CHW
        image = np.transpose(image, (2, 0, 1))
        
        # Add batch dimension
        image = np.expand_dims(image, axis=0)
        
        return image
    
    def postprocess(self, outputs: Dict[str, np.ndarray]) -> InferenceResult:
        """
        Default output postprocessing.
        Override in subclass for model-specific postprocessing.
        
        Args:
            outputs: Raw model outputs
        
        Returns:
            Processed InferenceResult
        """
        return InferenceResult(success=True, raw=outputs)
