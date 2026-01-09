"""
VisionBox Tests - Inference Engine Tests

Tests for inference engines and model manager.
"""

import pytest
import numpy as np


# =============================================================================
# MODEL CONFIG TESTS
# =============================================================================

@pytest.mark.inference
@pytest.mark.unit
class TestModelConfig:
    """Tests for model configuration."""
    
    def test_model_config_creation(self):
        """Test creating a model config."""
        from visionbox.inference.base import ModelConfig, EngineType, Precision
        
        config = ModelConfig(
            model_id="test-model",
            model_path="/path/to/model.onnx",
            engine_type=EngineType.ONNX,
            precision=Precision.FP16,
            device="cuda:0",
        )
        
        assert config.model_id == "test-model"
        assert config.engine_type == EngineType.ONNX
        assert config.precision == Precision.FP16
    
    def test_inference_result_creation(self):
        """Test creating an inference result."""
        from visionbox.inference.base import InferenceResult
        
        result = InferenceResult(
            success=True,
            latency_ms=25.5,
            boxes=np.array([[10, 20, 100, 200]]),
            scores=np.array([0.95]),
            class_ids=np.array([0]),
        )
        
        assert result.success
        assert result.latency_ms == 25.5
        assert len(result.boxes) == 1


# =============================================================================
# MODEL REGISTRY TESTS
# =============================================================================

@pytest.mark.inference
@pytest.mark.unit
class TestModelRegistry:
    """Tests for the model registry."""
    
    def test_predefined_models_exist(self):
        """Test that predefined models are registered."""
        from visionbox.model_hub import model_registry
        
        # Should have at least 5 predefined models
        models = model_registry.list_models()
        assert len(models) >= 5
    
    def test_get_model_by_id(self):
        """Test getting a model by ID."""
        from visionbox.model_hub import model_registry
        
        model = model_registry.get("rf-detr")
        assert model is not None
        assert model.model_id == "rf-detr"
        assert model.model_type == "detection"
    
    def test_get_nonexistent_model(self):
        """Test getting a non-existent model."""
        from visionbox.model_hub import model_registry
        
        model = model_registry.get("nonexistent")
        assert model is None
    
    def test_list_models_by_type(self):
        """Test filtering models by type."""
        from visionbox.model_hub import model_registry
        
        detection_models = model_registry.list_models(model_type="detection")
        assert len(detection_models) >= 1
        for model in detection_models:
            assert model.model_type == "detection"
    
    def test_search_models(self):
        """Test searching models."""
        from visionbox.model_hub import model_registry
        
        results = model_registry.search("detection")
        assert len(results) >= 1


# =============================================================================
# INFERENCE ENGINE TESTS
# =============================================================================

@pytest.mark.inference
@pytest.mark.unit
class TestInferenceEngines:
    """Tests for inference engines (mock mode)."""
    
    @pytest.mark.asyncio
    async def test_tensorrt_engine_mock(self, sample_image, temp_dir):
        """Test TensorRT engine in mock mode."""
        from visionbox.inference import TensorRTEngine
        from visionbox.inference.base import ModelConfig, EngineType, Precision
        
        config = ModelConfig(
            model_id="test-detection",
            model_path=str(temp_dir / "test.engine"),
            engine_type=EngineType.TENSORRT,
            precision=Precision.FP16,
        )
        
        engine = TensorRTEngine(config)
        
        # Load (mock mode)
        loaded = await engine.load()
        assert loaded
        
        # Infer (mock mode)
        result = await engine.infer({"image": sample_image})
        assert result.success
        
        # Unload
        unloaded = await engine.unload()
        assert unloaded
    
    @pytest.mark.asyncio
    async def test_onnx_engine_mock(self, sample_image, temp_dir):
        """Test ONNX engine in mock mode."""
        from visionbox.inference import ONNXEngine
        from visionbox.inference.base import ModelConfig, EngineType, Precision
        
        config = ModelConfig(
            model_id="test-embedding",
            model_path=str(temp_dir / "test.onnx"),
            engine_type=EngineType.ONNX,
            precision=Precision.FP16,
        )
        
        engine = ONNXEngine(config)
        
        loaded = await engine.load()
        assert loaded
        
        result = await engine.infer({"image": sample_image})
        assert result.success
        
        await engine.unload()
    
    @pytest.mark.asyncio
    async def test_llamacpp_engine_mock(self, temp_dir):
        """Test llama.cpp engine in mock mode."""
        from visionbox.inference import LlamaCppEngine
        from visionbox.inference.base import ModelConfig, EngineType, Precision
        
        config = ModelConfig(
            model_id="test-vlm",
            model_path=str(temp_dir / "test.gguf"),
            engine_type=EngineType.ONNX,  # Placeholder
            precision=Precision.Q4_K_M,
        )
        
        engine = LlamaCppEngine(config)
        
        loaded = await engine.load()
        assert loaded
        
        result = await engine.infer({
            "prompt": "What is in this image?",
            "task": "description",
        })
        assert result.success
        
        await engine.unload()


# =============================================================================
# MODEL MANAGER TESTS
# =============================================================================

@pytest.mark.inference
@pytest.mark.unit
class TestModelManager:
    """Tests for the model manager."""
    
    def test_register_defaults(self):
        """Test registering default models."""
        from visionbox.inference import model_manager
        
        model_manager.register_defaults()
        
        # Check that models are registered
        assert "rf-detr" in model_manager.registered_models
    
    @pytest.mark.asyncio
    async def test_load_and_infer(self, sample_image):
        """Test loading a model and running inference."""
        from visionbox.inference import model_manager
        
        model_manager.register_defaults()
        
        # Load model
        loaded = await model_manager.load("rf-detr")
        assert loaded
        
        # Run inference
        result = await model_manager.infer("rf-detr", {"image": sample_image})
        assert result.success
        
        # Unload
        await model_manager.unload("rf-detr")
