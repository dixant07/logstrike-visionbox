"""
VisionBox Inference - Model Manager

Manages model registration, loading, and lifecycle.
"""

import asyncio
from pathlib import Path
from typing import Dict, List, Optional, Type
import threading
import structlog

from .base import InferenceEngine, InferenceResult, ModelConfig, EngineType, Precision
from .tensorrt_engine import TensorRTEngine
from .onnx_engine import ONNXEngine
from .llamacpp_engine import LlamaCppEngine

logger = structlog.get_logger(__name__)


# Engine type to class mapping
ENGINE_CLASSES: Dict[EngineType, Type[InferenceEngine]] = {
    EngineType.TENSORRT: TensorRTEngine,
    EngineType.ONNX: ONNXEngine,
    EngineType.LLAMACPP: LlamaCppEngine,
}


class ModelManager:
    """
    Manages model registration, loading, and inference.
    
    Provides:
    - Model registry with configuration
    - Engine lifecycle management
    - Model loading/unloading
    - Concurrent inference support
    """
    
    _instance: Optional['ModelManager'] = None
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
        
        self._configs: Dict[str, ModelConfig] = {}
        self._engines: Dict[str, InferenceEngine] = {}
        self._load_lock = asyncio.Lock()
        
        self._initialized = True
        logger.info("ModelManager initialized")
    
    def register(self, config: ModelConfig):
        """
        Register a model configuration.
        
        Args:
            config: Model configuration
        """
        self._configs[config.model_id] = config
        logger.debug(f"Registered model: {config.model_id}")
    
    def register_defaults(self):
        """Register default model configurations."""
        from visionbox.core import get_settings
        settings = get_settings()
        
        models_dir = settings.inference.models_dir
        engines_dir = settings.inference.engines_dir
        
        # RF-DETR for object detection
        self.register(ModelConfig(
            model_id="rf-detr",
            model_path=str(engines_dir / "rf-detr-large.engine"),
            engine_type=EngineType.TENSORRT,
            precision=Precision.FP16,
            input_names=["images"],
            output_names=["boxes", "scores", "labels"],
            input_shapes={"images": (1, 3, 640, 640)},
            extra_config={
                "input_size": (640, 640),
                "confidence_threshold": 0.5,
                "nms_threshold": 0.4,
                "class_names": ["person", "shopping_cart", "product", "staff", "bag"],
            },
        ))
        
        # SAM2 for tracking
        self.register(ModelConfig(
            model_id="sam2",
            model_path=str(engines_dir / "sam2-base-plus.engine"),
            engine_type=EngineType.TENSORRT,
            precision=Precision.FP16,
            extra_config={
                "input_size": (1024, 1024),
                "max_objects": 100,
            },
        ))
        
        # SigLIP for embeddings
        self.register(ModelConfig(
            model_id="siglip",
            model_path=str(models_dir / "siglip-so400m.onnx"),
            engine_type=EngineType.ONNX,
            precision=Precision.FP16,
            extra_config={
                "input_size": (384, 384),
                "embedding_dim": 768,
                "normalize": True,
            },
        ))
        
        # SmolVLM2 for vision reasoning
        self.register(ModelConfig(
            model_id="smolvlm2",
            model_path=str(models_dir / "smolvlm2-2b-q4_k_m.gguf"),
            engine_type=EngineType.LLAMACPP,
            precision=Precision.Q4_K_M,
            extra_config={
                "context_window": 2048,
                "max_tokens": 256,
                "n_gpu_layers": 35,
                "temperature": 0.7,
            },
        ))
        
        logger.info(f"Registered {len(self._configs)} default models")
    
    async def load(self, model_id: str) -> Optional[InferenceEngine]:
        """
        Load a model by ID.
        
        Args:
            model_id: Model identifier
        
        Returns:
            Loaded inference engine or None
        """
        async with self._load_lock:
            # Check if already loaded
            if model_id in self._engines:
                return self._engines[model_id]
            
            # Get config
            config = self._configs.get(model_id)
            if not config:
                logger.error(f"Model not registered: {model_id}")
                return None
            
            # Create engine
            engine_class = ENGINE_CLASSES.get(config.engine_type)
            if not engine_class:
                logger.error(f"Unknown engine type: {config.engine_type}")
                return None
            
            engine = engine_class(config)
            
            # Load model
            if await engine.load():
                self._engines[model_id] = engine
                logger.info(f"Model loaded: {model_id}")
                return engine
            else:
                logger.error(f"Failed to load model: {model_id}")
                return None
    
    async def unload(self, model_id: str) -> bool:
        """
        Unload a model by ID.
        
        Args:
            model_id: Model identifier
        
        Returns:
            True if successful
        """
        async with self._load_lock:
            engine = self._engines.get(model_id)
            if engine:
                await engine.unload()
                del self._engines[model_id]
                logger.info(f"Model unloaded: {model_id}")
                return True
            return True
    
    async def unload_all(self):
        """Unload all models."""
        for model_id in list(self._engines.keys()):
            await self.unload(model_id)
    
    def get_engine(self, model_id: str) -> Optional[InferenceEngine]:
        """Get a loaded engine by ID."""
        return self._engines.get(model_id)
    
    async def infer(
        self,
        model_id: str,
        inputs: Dict,
        auto_load: bool = True,
    ) -> InferenceResult:
        """
        Run inference on a model.
        
        Args:
            model_id: Model identifier
            inputs: Input dictionary
            auto_load: Automatically load if not loaded
        
        Returns:
            Inference result
        """
        engine = self._engines.get(model_id)
        
        if engine is None:
            if auto_load:
                engine = await self.load(model_id)
            if engine is None:
                return InferenceResult(
                    success=False,
                    error=f"Model not loaded: {model_id}",
                )
        
        return await engine.infer(inputs)
    
    @property
    def loaded_models(self) -> List[str]:
        """Get list of loaded model IDs."""
        return list(self._engines.keys())
    
    @property
    def registered_models(self) -> List[str]:
        """Get list of registered model IDs."""
        return list(self._configs.keys())
    
    def get_model_info(self, model_id: str) -> Optional[Dict]:
        """Get model information."""
        config = self._configs.get(model_id)
        if not config:
            return None
        
        engine = self._engines.get(model_id)
        
        return {
            "model_id": config.model_id,
            "model_path": config.model_path,
            "engine_type": config.engine_type.value,
            "precision": config.precision.value,
            "device": config.device,
            "is_loaded": engine is not None and engine.is_loaded,
        }


# Global singleton
model_manager = ModelManager()
