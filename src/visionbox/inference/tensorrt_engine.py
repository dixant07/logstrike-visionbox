"""
VisionBox Inference - TensorRT Engine

NVIDIA TensorRT inference engine for optimized GPU inference.
Supports RF-DETR, SAM2, and other detection/tracking models.
"""

import asyncio
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import structlog

from .base import InferenceEngine, InferenceResult, ModelConfig, Precision

logger = structlog.get_logger(__name__)


class TensorRTEngine(InferenceEngine):
    """
    TensorRT inference engine.
    
    Provides high-performance GPU inference using NVIDIA TensorRT.
    Supports FP16 and INT8 precision modes.
    
    Usage:
        config = ModelConfig(
            model_id="rf-detr",
            model_path="/models/rf-detr.engine",
            engine_type=EngineType.TENSORRT,
            precision=Precision.FP16,
        )
        engine = TensorRTEngine(config)
        await engine.load()
        result = await engine.infer({"image": frame})
        await engine.unload()
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        self._trt_runtime = None
        self._trt_engine = None
        self._context = None
        self._stream = None
        
        # Input/output bindings
        self._input_bindings: Dict[str, Dict] = {}
        self._output_bindings: Dict[str, Dict] = {}
        
        # CUDA memory
        self._d_inputs: Dict[str, Any] = {}
        self._d_outputs: Dict[str, Any] = {}
        self._h_outputs: Dict[str, np.ndarray] = {}
        
        # Model-specific config
        self._class_names = config.extra_config.get("class_names", [])
        self._conf_threshold = config.extra_config.get("confidence_threshold", 0.5)
        self._nms_threshold = config.extra_config.get("nms_threshold", 0.4)
    
    async def load(self) -> bool:
        """Load TensorRT engine from file."""
        if self._loaded:
            return True
        
        try:
            # Import TensorRT (may not be available on all systems)
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit
            
            engine_path = Path(self.config.model_path)
            
            if not engine_path.exists():
                # Try to build engine from ONNX
                onnx_path = engine_path.with_suffix(".onnx")
                if onnx_path.exists():
                    logger.info(f"Building TensorRT engine from {onnx_path}")
                    await self._build_engine(onnx_path, engine_path)
                else:
                    logger.error(f"Engine file not found: {engine_path}")
                    return False
            
            # Load engine
            logger.info(f"Loading TensorRT engine from {engine_path}")
            
            trt_logger = trt.Logger(trt.Logger.WARNING)
            self._trt_runtime = trt.Runtime(trt_logger)
            
            with open(engine_path, "rb") as f:
                self._trt_engine = self._trt_runtime.deserialize_cuda_engine(f.read())
            
            if self._trt_engine is None:
                logger.error("Failed to deserialize TensorRT engine")
                return False
            
            # Create execution context
            self._context = self._trt_engine.create_execution_context()
            self._stream = cuda.Stream()
            
            # Setup bindings
            await self._setup_bindings()
            
            self._loaded = True
            logger.info(
                "TensorRT engine loaded",
                model_id=self.config.model_id,
                precision=self.config.precision.value,
            )
            return True
            
        except ImportError as e:
            logger.warning(
                "TensorRT not available, using mock inference",
                error=str(e),
            )
            self._loaded = True  # Allow mock inference
            return True
        except Exception as e:
            logger.error(f"Failed to load TensorRT engine: {e}")
            return False
    
    async def _build_engine(self, onnx_path: Path, engine_path: Path) -> bool:
        """Build TensorRT engine from ONNX model."""
        try:
            import tensorrt as trt
            
            trt_logger = trt.Logger(trt.Logger.WARNING)
            builder = trt.Builder(trt_logger)
            network = builder.create_network(
                1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
            )
            parser = trt.OnnxParser(network, trt_logger)
            
            # Parse ONNX
            with open(onnx_path, "rb") as f:
                if not parser.parse(f.read()):
                    for i in range(parser.num_errors):
                        logger.error(f"ONNX parse error: {parser.get_error(i)}")
                    return False
            
            # Build config
            config = builder.create_builder_config()
            config.max_workspace_size = self.config.workspace_mb * (1 << 20)
            
            # Set precision
            if self.config.precision == Precision.FP16:
                if builder.platform_has_fast_fp16:
                    config.set_flag(trt.BuilderFlag.FP16)
            elif self.config.precision == Precision.INT8:
                if builder.platform_has_fast_int8:
                    config.set_flag(trt.BuilderFlag.INT8)
                    # TODO: Add calibrator for INT8
            
            # Build engine
            engine = builder.build_engine(network, config)
            if engine is None:
                logger.error("Failed to build TensorRT engine")
                return False
            
            # Serialize and save
            with open(engine_path, "wb") as f:
                f.write(engine.serialize())
            
            logger.info(f"TensorRT engine saved to {engine_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to build TensorRT engine: {e}")
            return False
    
    async def _setup_bindings(self):
        """Setup input/output bindings and allocate CUDA memory."""
        try:
            import pycuda.driver as cuda
            
            for i in range(self._trt_engine.num_bindings):
                name = self._trt_engine.get_binding_name(i)
                dtype = self._trt_engine.get_binding_dtype(i)
                shape = self._trt_engine.get_binding_shape(i)
                
                # Handle dynamic shapes
                if -1 in shape:
                    shape = self.config.input_shapes.get(name, shape)
                
                size = int(np.prod(shape)) * dtype.itemsize
                
                if self._trt_engine.binding_is_input(i):
                    self._input_bindings[name] = {
                        "index": i,
                        "dtype": dtype,
                        "shape": shape,
                        "size": size,
                    }
                    self._d_inputs[name] = cuda.mem_alloc(size)
                else:
                    self._output_bindings[name] = {
                        "index": i,
                        "dtype": dtype,
                        "shape": shape,
                        "size": size,
                    }
                    self._d_outputs[name] = cuda.mem_alloc(size)
                    
                    # Allocate host output buffer
                    np_dtype = self._trt_dtype_to_numpy(dtype)
                    self._h_outputs[name] = np.empty(shape, dtype=np_dtype)
            
            logger.debug(
                "TensorRT bindings setup",
                inputs=list(self._input_bindings.keys()),
                outputs=list(self._output_bindings.keys()),
            )
            
        except ImportError:
            pass  # pycuda not available
    
    def _trt_dtype_to_numpy(self, dtype) -> np.dtype:
        """Convert TensorRT dtype to numpy dtype."""
        import tensorrt as trt
        mapping = {
            trt.float32: np.float32,
            trt.float16: np.float16,
            trt.int32: np.int32,
            trt.int8: np.int8,
        }
        return mapping.get(dtype, np.float32)
    
    async def unload(self) -> bool:
        """Unload TensorRT engine and free resources."""
        if not self._loaded:
            return True
        
        try:
            # Free CUDA memory
            for d_input in self._d_inputs.values():
                if d_input:
                    d_input.free()
            for d_output in self._d_outputs.values():
                if d_output:
                    d_output.free()
            
            self._d_inputs.clear()
            self._d_outputs.clear()
            self._h_outputs.clear()
            
            # Release TensorRT resources
            if self._context:
                del self._context
                self._context = None
            if self._trt_engine:
                del self._trt_engine
                self._trt_engine = None
            if self._trt_runtime:
                del self._trt_runtime
                self._trt_runtime = None
            
            self._loaded = False
            logger.info("TensorRT engine unloaded", model_id=self.config.model_id)
            return True
            
        except Exception as e:
            logger.error(f"Error unloading TensorRT engine: {e}")
            return False
    
    async def infer(self, inputs: Dict[str, Any]) -> InferenceResult:
        """Run inference on inputs."""
        if not self._loaded:
            return InferenceResult(success=False, error="Engine not loaded")
        
        start_time = time.time()
        
        try:
            # Check if we have actual TensorRT available
            if self._trt_engine is None:
                # Mock inference for development
                return await self._mock_infer(inputs)
            
            import pycuda.driver as cuda
            
            # Preprocess image
            image = inputs.get("image")
            if image is None:
                return InferenceResult(success=False, error="No image provided")
            
            input_tensor = self.preprocess(image)
            
            # Copy input to device
            input_name = list(self._input_bindings.keys())[0]
            cuda.memcpy_htod_async(
                self._d_inputs[input_name],
                input_tensor.astype(np.float32).ravel(),
                self._stream,
            )
            
            # Execute inference
            bindings = []
            for name in self._input_bindings:
                bindings.append(int(self._d_inputs[name]))
            for name in self._output_bindings:
                bindings.append(int(self._d_outputs[name]))
            
            self._context.execute_async_v2(
                bindings=bindings,
                stream_handle=self._stream.handle,
            )
            
            # Copy outputs to host
            for name in self._output_bindings:
                cuda.memcpy_dtoh_async(
                    self._h_outputs[name],
                    self._d_outputs[name],
                    self._stream,
                )
            
            self._stream.synchronize()
            
            # Postprocess
            result = self._postprocess_detections(
                {name: arr.copy() for name, arr in self._h_outputs.items()}
            )
            result.latency_ms = (time.time() - start_time) * 1000
            
            return result
            
        except Exception as e:
            logger.error(f"TensorRT inference error: {e}")
            return InferenceResult(
                success=False,
                error=str(e),
                latency_ms=(time.time() - start_time) * 1000,
            )
    
    async def _mock_infer(self, inputs: Dict[str, Any]) -> InferenceResult:
        """Mock inference for development without TensorRT."""
        await asyncio.sleep(0.02)  # Simulate inference time
        
        image = inputs.get("image")
        h, w = image.shape[:2] if image is not None else (640, 640)
        
        # Generate mock detections
        import random
        num_detections = random.randint(1, 5)
        
        boxes = []
        scores = []
        labels = []
        
        for _ in range(num_detections):
            x1 = random.uniform(0.1, 0.5)
            y1 = random.uniform(0.1, 0.5)
            x2 = x1 + random.uniform(0.1, 0.3)
            y2 = y1 + random.uniform(0.1, 0.4)
            boxes.append([x1, y1, min(x2, 1.0), min(y2, 1.0)])
            scores.append(random.uniform(0.6, 0.99))
            labels.append(random.randint(0, 2))
        
        return InferenceResult(
            success=True,
            boxes=np.array(boxes),
            scores=np.array(scores),
            labels=np.array(labels),
            class_names=["person", "shopping_cart", "product"][:len(labels)],
            latency_ms=20.0,
        )
    
    def _postprocess_detections(
        self,
        outputs: Dict[str, np.ndarray],
    ) -> InferenceResult:
        """Postprocess detection outputs."""
        # This depends on model output format
        # RF-DETR outputs: boxes, scores, labels
        
        boxes = outputs.get("boxes", outputs.get("pred_boxes"))
        scores = outputs.get("scores", outputs.get("pred_scores"))
        labels = outputs.get("labels", outputs.get("pred_labels"))
        
        if boxes is None or scores is None:
            return InferenceResult(success=True, raw=outputs)
        
        # Apply confidence threshold
        if scores is not None:
            mask = scores >= self._conf_threshold
            boxes = boxes[mask] if boxes is not None else None
            scores = scores[mask]
            labels = labels[mask] if labels is not None else None
        
        # Map labels to class names
        class_names = None
        if labels is not None and self._class_names:
            class_names = [
                self._class_names[int(l)] if int(l) < len(self._class_names) else f"class_{l}"
                for l in labels
            ]
        
        return InferenceResult(
            success=True,
            boxes=boxes,
            scores=scores,
            labels=labels,
            class_names=class_names,
        )
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for RF-DETR / detection models."""
        import cv2
        
        # Get input size from config
        input_size = self.config.extra_config.get("input_size", (640, 640))
        
        # Resize maintaining aspect ratio with padding
        h, w = image.shape[:2]
        scale = min(input_size[0] / w, input_size[1] / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Pad to target size
        padded = np.full((input_size[1], input_size[0], 3), 114, dtype=np.uint8)
        padded[:new_h, :new_w] = resized
        
        # BGR to RGB
        padded = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        
        # Normalize
        padded = padded.astype(np.float32) / 255.0
        
        # Mean/std normalization (ImageNet)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        padded = (padded - mean) / std
        
        # HWC to CHW
        padded = np.transpose(padded, (2, 0, 1))
        
        # Add batch dim
        return np.expand_dims(padded, axis=0)
