"""
VisionBox Inference Package

Inference engine wrappers for various backends.
"""

from .base import InferenceEngine, InferenceResult
from .tensorrt_engine import TensorRTEngine
from .onnx_engine import ONNXEngine
from .llamacpp_engine import LlamaCppEngine
from .manager import ModelManager, model_manager

__all__ = [
    "InferenceEngine",
    "InferenceResult",
    "TensorRTEngine",
    "ONNXEngine",
    "LlamaCppEngine",
    "ModelManager",
    "model_manager",
]
