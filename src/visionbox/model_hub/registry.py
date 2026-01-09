"""
VisionBox Model Hub - Registry

Model metadata registry with predefined model configurations.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum
from pathlib import Path
import json
import threading
import structlog

logger = structlog.get_logger(__name__)


class ModelSource(str, Enum):
    """Model source types."""
    HUGGINGFACE = "huggingface"
    LOCAL = "local"
    GCS = "gcs"
    S3 = "s3"
    URL = "url"


class ModelFormat(str, Enum):
    """Model file formats."""
    ONNX = "onnx"
    TENSORRT = "engine"
    PYTORCH = "pt"
    SAFETENSORS = "safetensors"
    GGUF = "gguf"


@dataclass
class ModelInfo:
    """Model metadata and configuration."""
    model_id: str
    name: str
    description: str
    version: str
    
    # Source configuration
    source: ModelSource
    repo_id: Optional[str] = None  # HuggingFace repo ID
    filename: Optional[str] = None  # Specific file to download
    url: Optional[str] = None  # Direct download URL
    
    # Model details
    format: ModelFormat = ModelFormat.ONNX
    model_type: str = "detection"  # detection, tracking, embedding, vlm
    input_size: tuple = (640, 640)
    precision: str = "fp16"
    
    # Hardware requirements
    gpu_memory_mb: int = 0
    edge_optimized: bool = True
    
    # Variants
    variants: List[str] = field(default_factory=list)
    default_variant: str = ""
    
    # Config
    default_config: Dict[str, Any] = field(default_factory=dict)
    
    # Local state
    local_path: Optional[str] = None
    is_downloaded: bool = False
    file_size_mb: float = 0.0


# =============================================================================
# PREDEFINED MODELS
# =============================================================================

PREDEFINED_MODELS: Dict[str, ModelInfo] = {
    # RF-DETR Object Detection
    "rf-detr": ModelInfo(
        model_id="rf-detr",
        name="RF-DETR",
        description="Real-time object detection with DETR architecture, optimized for edge devices",
        version="1.0.0",
        source=ModelSource.HUGGINGFACE,
        repo_id="roboflow/rf-detr-l",
        filename="model.onnx",
        format=ModelFormat.ONNX,
        model_type="detection",
        input_size=(640, 640),
        precision="fp16",
        gpu_memory_mb=1024,
        edge_optimized=True,
        variants=["rf-detr-s", "rf-detr-m", "rf-detr-l", "rf-detr-x"],
        default_variant="rf-detr-l",
        default_config={
            "confidence_threshold": 0.5,
            "nms_threshold": 0.4,
            "max_detections": 100,
            "class_names": ["person", "shopping_cart", "product", "staff", "bag"],
        },
    ),
    
    # SAM2 Object Tracking
    "sam2": ModelInfo(
        model_id="sam2",
        name="SAM2",
        description="Segment Anything Model 2 for object tracking and segmentation",
        version="1.0.0",
        source=ModelSource.HUGGINGFACE,
        repo_id="facebook/sam2-hiera-base-plus",
        filename="sam2_hiera_base_plus.pt",
        format=ModelFormat.PYTORCH,
        model_type="tracking",
        input_size=(1024, 1024),
        precision="fp16",
        gpu_memory_mb=2048,
        edge_optimized=True,
        variants=["sam2-tiny", "sam2-small", "sam2-base-plus", "sam2-large"],
        default_variant="sam2-base-plus",
        default_config={
            "max_objects": 100,
            "track_thresh": 0.5,
            "match_thresh": 0.8,
        },
    ),
    
    # SigLIP Embeddings
    "siglip": ModelInfo(
        model_id="siglip",
        name="SigLIP",
        description="Vision-language embedding model for image-text similarity",
        version="1.0.0",
        source=ModelSource.HUGGINGFACE,
        repo_id="google/siglip-so400m-patch14-384",
        format=ModelFormat.ONNX,
        model_type="embedding",
        input_size=(384, 384),
        precision="fp16",
        gpu_memory_mb=512,
        edge_optimized=True,
        variants=["siglip-base", "siglip-large", "siglip-so400m"],
        default_variant="siglip-so400m",
        default_config={
            "embedding_dim": 768,
            "normalize": True,
        },
    ),
    
    # SmolVLM2 Vision-Language Model
    "smolvlm2": ModelInfo(
        model_id="smolvlm2",
        name="SmolVLM2",
        description="Compact vision-language model for edge inference",
        version="2.0.0",
        source=ModelSource.HUGGINGFACE,
        repo_id="HuggingFaceTB/SmolVLM2-2.2B-Instruct",
        filename="smolvlm2-2.2b-instruct-q4_k_m.gguf",
        format=ModelFormat.GGUF,
        model_type="vlm",
        input_size=(384, 384),
        precision="q4_k_m",
        gpu_memory_mb=3072,
        edge_optimized=True,
        variants=["smolvlm2-256m", "smolvlm2-500m", "smolvlm2-2b"],
        default_variant="smolvlm2-2b",
        default_config={
            "context_window": 2048,
            "max_tokens": 256,
            "temperature": 0.7,
            "top_p": 0.9,
            "n_gpu_layers": 35,
        },
    ),
    
    # ByteTrack
    "bytetrack": ModelInfo(
        model_id="bytetrack",
        name="ByteTrack",
        description="Simple and effective multi-object tracking",
        version="1.0.0",
        source=ModelSource.LOCAL,
        format=ModelFormat.ONNX,
        model_type="tracking",
        input_size=(640, 640),
        precision="fp16",
        gpu_memory_mb=256,
        edge_optimized=True,
        default_config={
            "track_thresh": 0.5,
            "track_buffer": 30,
            "match_thresh": 0.8,
        },
    ),
}


# =============================================================================
# MODEL REGISTRY
# =============================================================================

class ModelRegistry:
    """
    Central registry for model metadata and configurations.
    
    Features:
    - Predefined model catalog
    - Custom model registration
    - Model discovery and search
    - Version management
    """
    
    _instance: Optional['ModelRegistry'] = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self._models: Dict[str, ModelInfo] = {}
        self._cache_dir: Optional[Path] = None
        
        # Load predefined models
        for model_id, model_info in PREDEFINED_MODELS.items():
            self._models[model_id] = model_info
        
        self._initialized = True
        logger.info(f"ModelRegistry initialized with {len(self._models)} models")
    
    def set_cache_dir(self, cache_dir: Path):
        """Set the model cache directory."""
        self._cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Update local paths
        for model_id, model_info in self._models.items():
            model_path = self._get_model_path(model_info)
            model_info.local_path = str(model_path)
            model_info.is_downloaded = model_path.exists()
    
    def _get_model_path(self, model_info: ModelInfo) -> Path:
        """Get the local path for a model."""
        if self._cache_dir is None:
            from visionbox.core import get_settings
            settings = get_settings()
            self._cache_dir = settings.inference.models_dir
        
        ext = model_info.format.value
        variant = model_info.default_variant or model_info.model_id
        return self._cache_dir / f"{variant}.{ext}"
    
    def register(self, model_info: ModelInfo):
        """Register a custom model."""
        self._models[model_info.model_id] = model_info
        logger.info(f"Registered model: {model_info.model_id}")
    
    def get(self, model_id: str) -> Optional[ModelInfo]:
        """Get model info by ID."""
        return self._models.get(model_id)
    
    def list_models(
        self,
        model_type: Optional[str] = None,
        edge_only: bool = False,
    ) -> List[ModelInfo]:
        """List available models with optional filtering."""
        models = list(self._models.values())
        
        if model_type:
            models = [m for m in models if m.model_type == model_type]
        
        if edge_only:
            models = [m for m in models if m.edge_optimized]
        
        return models
    
    def search(self, query: str) -> List[ModelInfo]:
        """Search models by name or description."""
        query = query.lower()
        results = []
        
        for model in self._models.values():
            if (query in model.name.lower() or 
                query in model.description.lower() or
                query in model.model_id.lower()):
                results.append(model)
        
        return results
    
    def get_downloaded(self) -> List[ModelInfo]:
        """Get list of downloaded models."""
        return [m for m in self._models.values() if m.is_downloaded]
    
    def get_pending(self) -> List[ModelInfo]:
        """Get list of models not yet downloaded."""
        return [m for m in self._models.values() if not m.is_downloaded]
    
    def update_status(self, model_id: str, is_downloaded: bool, local_path: Optional[str] = None):
        """Update model download status."""
        model = self._models.get(model_id)
        if model:
            model.is_downloaded = is_downloaded
            if local_path:
                model.local_path = local_path
    
    def to_dict(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Get model info as dictionary."""
        model = self._models.get(model_id)
        if not model:
            return None
        
        return {
            "model_id": model.model_id,
            "name": model.name,
            "description": model.description,
            "version": model.version,
            "model_type": model.model_type,
            "format": model.format.value,
            "precision": model.precision,
            "input_size": list(model.input_size),
            "gpu_memory_mb": model.gpu_memory_mb,
            "edge_optimized": model.edge_optimized,
            "variants": model.variants,
            "is_downloaded": model.is_downloaded,
            "local_path": model.local_path,
        }


# Global singleton
model_registry = ModelRegistry()
