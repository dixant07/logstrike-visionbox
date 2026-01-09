"""
VisionBox Inference - ONNX Runtime Engine

ONNX Runtime inference engine for cross-platform inference.
Supports SigLIP embeddings and general ONNX models.
"""

import asyncio
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np
import structlog

from .base import InferenceEngine, InferenceResult, ModelConfig, Precision

logger = structlog.get_logger(__name__)


class ONNXEngine(InferenceEngine):
    """
    ONNX Runtime inference engine.
    
    Provides cross-platform inference using ONNX Runtime.
    Supports CPU, CUDA, and TensorRT execution providers.
    
    Usage:
        config = ModelConfig(
            model_id="siglip",
            model_path="/models/siglip.onnx",
            engine_type=EngineType.ONNX,
        )
        engine = ONNXEngine(config)
        await engine.load()
        result = await engine.infer({"image": frame})
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        self._session = None
        self._input_names: List[str] = []
        self._output_names: List[str] = []
        self._input_shapes: Dict[str, tuple] = {}
        
        # Model-specific config
        self._embedding_dim = config.extra_config.get("embedding_dim", 768)
        self._normalize = config.extra_config.get("normalize", True)
    
    async def load(self) -> bool:
        """Load ONNX model."""
        if self._loaded:
            return True
        
        try:
            import onnxruntime as ort
            
            model_path = Path(self.config.model_path)
            
            if not model_path.exists():
                logger.error(f"ONNX model not found: {model_path}")
                # Allow mock inference
                self._loaded = True
                return True
            
            logger.info(f"Loading ONNX model from {model_path}")
            
            # Configure session options
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            
            # Choose execution provider
            providers = self._get_providers()
            
            self._session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_options,
                providers=providers,
            )
            
            # Get input/output info
            for inp in self._session.get_inputs():
                self._input_names.append(inp.name)
                self._input_shapes[inp.name] = inp.shape
            
            for out in self._session.get_outputs():
                self._output_names.append(out.name)
            
            self._loaded = True
            logger.info(
                "ONNX model loaded",
                model_id=self.config.model_id,
                providers=providers,
                inputs=self._input_names,
                outputs=self._output_names,
            )
            return True
            
        except ImportError:
            logger.warning("ONNX Runtime not available, using mock inference")
            self._loaded = True
            return True
        except Exception as e:
            logger.error(f"Failed to load ONNX model: {e}")
            return False
    
    def _get_providers(self) -> List[str]:
        """Get available execution providers."""
        import onnxruntime as ort
        
        available = ort.get_available_providers()
        
        # Prefer GPU providers
        if "cuda" in self.config.device.lower():
            if "CUDAExecutionProvider" in available:
                return [
                    ("CUDAExecutionProvider", {
                        "device_id": int(self.config.device.split(":")[-1]) if ":" in self.config.device else 0,
                    }),
                    "CPUExecutionProvider",
                ]
            elif "TensorrtExecutionProvider" in available:
                return [
                    "TensorrtExecutionProvider",
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ]
        
        return ["CPUExecutionProvider"]
    
    async def unload(self) -> bool:
        """Unload ONNX model."""
        if not self._loaded:
            return True
        
        self._session = None
        self._input_names.clear()
        self._output_names.clear()
        self._input_shapes.clear()
        
        self._loaded = False
        logger.info("ONNX model unloaded", model_id=self.config.model_id)
        return True
    
    async def infer(self, inputs: Dict[str, Any]) -> InferenceResult:
        """Run inference on inputs."""
        if not self._loaded:
            return InferenceResult(success=False, error="Engine not loaded")
        
        start_time = time.time()
        
        try:
            # Check if we have actual ONNX Runtime
            if self._session is None:
                return await self._mock_infer(inputs)
            
            # Preprocess
            image = inputs.get("image")
            images = inputs.get("images", [image] if image is not None else [])
            
            if not images or images[0] is None:
                return InferenceResult(success=False, error="No images provided")
            
            # Batch preprocess
            batch = np.stack([self.preprocess(img)[0] for img in images])
            
            # Run inference
            feed_dict = {self._input_names[0]: batch.astype(np.float32)}
            outputs = self._session.run(self._output_names, feed_dict)
            
            # Postprocess
            result = self._postprocess_embeddings(outputs)
            result.latency_ms = (time.time() - start_time) * 1000
            
            return result
            
        except Exception as e:
            logger.error(f"ONNX inference error: {e}")
            return InferenceResult(
                success=False,
                error=str(e),
                latency_ms=(time.time() - start_time) * 1000,
            )
    
    async def _mock_infer(self, inputs: Dict[str, Any]) -> InferenceResult:
        """Mock inference for development."""
        await asyncio.sleep(0.01)
        
        image = inputs.get("image")
        images = inputs.get("images", [image] if image is not None else [])
        num_images = len(images) if images else 1
        
        # Generate random embeddings
        embeddings = np.random.randn(num_images, self._embedding_dim).astype(np.float32)
        
        if self._normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / (norms + 1e-8)
        
        return InferenceResult(
            success=True,
            embeddings=embeddings,
            latency_ms=10.0,
        )
    
    def _postprocess_embeddings(self, outputs: List[np.ndarray]) -> InferenceResult:
        """Postprocess embedding outputs."""
        embeddings = outputs[0]
        
        # Normalize if configured
        if self._normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / (norms + 1e-8)
        
        return InferenceResult(
            success=True,
            embeddings=embeddings,
        )
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for SigLIP / CLIP models."""
        import cv2
        
        # SigLIP uses 384x384 input
        input_size = self.config.extra_config.get("input_size", (384, 384))
        
        # Resize
        resized = cv2.resize(image, input_size, interpolation=cv2.INTER_LINEAR)
        
        # BGR to RGB
        resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to 0-1
        resized = resized.astype(np.float32) / 255.0
        
        # CLIP/SigLIP normalization
        mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
        std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
        resized = (resized - mean) / std
        
        # HWC to CHW
        resized = np.transpose(resized, (2, 0, 1))
        
        return np.expand_dims(resized, axis=0)
    
    async def embed_text(self, texts: List[str]) -> InferenceResult:
        """Generate embeddings for text (if model supports it)."""
        if not self._loaded:
            return InferenceResult(success=False, error="Engine not loaded")
        
        # SigLIP supports text encoding
        # This would require a tokenizer and text encoder
        # For now, return mock embeddings
        
        num_texts = len(texts)
        embeddings = np.random.randn(num_texts, self._embedding_dim).astype(np.float32)
        
        if self._normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / (norms + 1e-8)
        
        return InferenceResult(
            success=True,
            embeddings=embeddings,
            text="; ".join(texts),
        )
