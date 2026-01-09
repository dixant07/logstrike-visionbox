"""
VisionBox Workers - Model Tasks

Background tasks for model management.
"""

import asyncio
from datetime import datetime
from typing import Optional, Dict, Any
import structlog

from visionbox.workers.celery_app import celery_app

logger = structlog.get_logger(__name__)


@celery_app.task(bind=True, name="model_tasks.download_model")
def download_model(
    self,
    model_id: str,
    variant: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Download a model in the background.
    
    Args:
        model_id: Model identifier
        variant: Optional model variant
        force: Force re-download
    
    Returns:
        Download result with status and path
    """
    from visionbox.model_hub import model_registry, ModelDownloader
    from visionbox.model_hub.downloader import DownloadStatus
    from visionbox.core import get_settings
    
    settings = get_settings()
    model_registry.set_cache_dir(settings.inference.models_dir)
    
    logger.info(f"Starting model download: {model_id}")
    
    # Update task state
    self.update_state(
        state="DOWNLOADING",
        meta={"model_id": model_id, "progress": 0.0},
    )
    
    downloader = ModelDownloader()
    
    def on_progress(progress):
        self.update_state(
            state="DOWNLOADING",
            meta={
                "model_id": model_id,
                "progress": progress.progress,
                "downloaded_bytes": progress.downloaded_bytes,
                "total_bytes": progress.total_bytes,
                "speed_bps": progress.speed_bps,
            },
        )
    
    # Run async download in sync context
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    try:
        result = loop.run_until_complete(
            downloader.download(
                model_id,
                variant=variant,
                force=force,
                on_progress=on_progress,
            )
        )
    finally:
        loop.close()
    
    if result.status == DownloadStatus.COMPLETED:
        logger.info(f"Model download completed: {model_id}")
        return {
            "status": "completed",
            "model_id": model_id,
            "local_path": model_registry.get(model_id).local_path,
        }
    else:
        logger.error(f"Model download failed: {result.error}")
        return {
            "status": "failed",
            "model_id": model_id,
            "error": result.error,
        }


@celery_app.task(bind=True, name="model_tasks.build_tensorrt_engine")
def build_tensorrt_engine(
    self,
    model_id: str,
    precision: str = "fp16",
    workspace_mb: int = 4096,
) -> Dict[str, Any]:
    """
    Build TensorRT engine from ONNX model.
    
    Args:
        model_id: Model identifier
        precision: Target precision (fp16, fp32, int8)
        workspace_mb: Workspace size in MB
    
    Returns:
        Build result with engine path
    """
    from visionbox.core import get_settings
    from pathlib import Path
    
    settings = get_settings()
    models_dir = settings.inference.models_dir
    engines_dir = settings.inference.engines_dir
    
    onnx_path = models_dir / f"{model_id}.onnx"
    engine_path = engines_dir / f"{model_id}.engine"
    
    if not onnx_path.exists():
        return {"status": "failed", "error": f"ONNX model not found: {onnx_path}"}
    
    logger.info(f"Building TensorRT engine: {model_id}")
    
    self.update_state(
        state="BUILDING",
        meta={"model_id": model_id, "stage": "parsing"},
    )
    
    try:
        import tensorrt as trt
        
        trt_logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(trt_logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, trt_logger)
        
        # Parse ONNX
        self.update_state(state="BUILDING", meta={"stage": "parsing"})
        
        with open(onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
                return {"status": "failed", "error": f"Parse errors: {errors}"}
        
        # Configure builder
        self.update_state(state="BUILDING", meta={"stage": "configuring"})
        
        config = builder.create_builder_config()
        config.max_workspace_size = workspace_mb * (1 << 20)
        
        if precision == "fp16" and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        elif precision == "int8" and builder.platform_has_fast_int8:
            config.set_flag(trt.BuilderFlag.INT8)
        
        # Build engine
        self.update_state(state="BUILDING", meta={"stage": "building"})
        
        engine = builder.build_engine(network, config)
        
        if engine is None:
            return {"status": "failed", "error": "Failed to build engine"}
        
        # Save engine
        self.update_state(state="BUILDING", meta={"stage": "saving"})
        
        engines_dir.mkdir(parents=True, exist_ok=True)
        with open(engine_path, "wb") as f:
            f.write(engine.serialize())
        
        logger.info(f"TensorRT engine built: {engine_path}")
        
        return {
            "status": "completed",
            "model_id": model_id,
            "engine_path": str(engine_path),
            "precision": precision,
        }
        
    except ImportError:
        return {"status": "failed", "error": "TensorRT not installed"}
    except Exception as e:
        logger.error(f"Engine build failed: {e}")
        return {"status": "failed", "error": str(e)}


@celery_app.task(bind=True, name="model_tasks.download_all_models")
def download_all_models(self) -> Dict[str, Any]:
    """Download all default models."""
    from visionbox.model_hub import model_registry
    
    results = {}
    models = list(model_registry._models.keys())
    
    for i, model_id in enumerate(models):
        self.update_state(
            state="DOWNLOADING",
            meta={
                "current_model": model_id,
                "progress": i / len(models),
                "completed": i,
                "total": len(models),
            },
        )
        
        # Download synchronously
        result = download_model.apply(args=[model_id]).get()
        results[model_id] = result
    
    success = sum(1 for r in results.values() if r.get("status") == "completed")
    failed = len(results) - success
    
    return {
        "status": "completed",
        "success_count": success,
        "failed_count": failed,
        "results": results,
    }


@celery_app.task(name="model_tasks.health_check")
def health_check() -> Dict[str, Any]:
    """Periodic health check task."""
    from visionbox.model_hub import model_registry
    from visionbox.core import get_settings
    
    settings = get_settings()
    model_registry.set_cache_dir(settings.inference.models_dir)
    
    downloaded = model_registry.get_downloaded()
    pending = model_registry.get_pending()
    
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "models_downloaded": len(downloaded),
        "models_pending": len(pending),
    }
