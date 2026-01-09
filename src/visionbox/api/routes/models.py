"""
VisionBox API - Model Routes

Endpoints for model management: list, download, status.
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from datetime import datetime

router = APIRouter()


# =============================================================================
# SCHEMAS
# =============================================================================

class ModelInfoResponse(BaseModel):
    model_id: str
    name: str
    description: str
    version: str
    model_type: str
    format: str
    precision: str
    input_size: List[int]
    gpu_memory_mb: int
    edge_optimized: bool
    variants: List[str]
    is_downloaded: bool
    local_path: Optional[str]


class ModelListResponse(BaseModel):
    items: List[ModelInfoResponse]
    total: int


class DownloadRequest(BaseModel):
    variant: Optional[str] = None
    force: bool = False


class DownloadProgressResponse(BaseModel):
    model_id: str
    status: str
    progress: float
    downloaded_bytes: int
    total_bytes: int
    speed_bps: float
    eta_seconds: float
    error: Optional[str] = None


# In-memory download tracking
_active_downloads: Dict[str, DownloadProgressResponse] = {}


# =============================================================================
# ROUTES
# =============================================================================

@router.get("", response_model=ModelListResponse)
async def list_models(
    model_type: Optional[str] = None,
    downloaded_only: bool = False,
):
    """List available models."""
    from visionbox.model_hub import model_registry
    from visionbox.core import get_settings
    
    settings = get_settings()
    model_registry.set_cache_dir(settings.inference.models_dir)
    
    models = model_registry.list_models(model_type=model_type)
    
    if downloaded_only:
        models = [m for m in models if m.is_downloaded]
    
    items = [
        ModelInfoResponse(
            model_id=m.model_id,
            name=m.name,
            description=m.description,
            version=m.version,
            model_type=m.model_type,
            format=m.format.value,
            precision=m.precision,
            input_size=list(m.input_size),
            gpu_memory_mb=m.gpu_memory_mb,
            edge_optimized=m.edge_optimized,
            variants=m.variants,
            is_downloaded=m.is_downloaded,
            local_path=m.local_path,
        )
        for m in models
    ]
    
    return ModelListResponse(items=items, total=len(items))


@router.get("/{model_id}", response_model=ModelInfoResponse)
async def get_model(model_id: str):
    """Get model details."""
    from visionbox.model_hub import model_registry
    from visionbox.core import get_settings
    
    settings = get_settings()
    model_registry.set_cache_dir(settings.inference.models_dir)
    
    model = model_registry.get(model_id)
    if not model:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    
    return ModelInfoResponse(
        model_id=model.model_id,
        name=model.name,
        description=model.description,
        version=model.version,
        model_type=model.model_type,
        format=model.format.value,
        precision=model.precision,
        input_size=list(model.input_size),
        gpu_memory_mb=model.gpu_memory_mb,
        edge_optimized=model.edge_optimized,
        variants=model.variants,
        is_downloaded=model.is_downloaded,
        local_path=model.local_path,
    )


@router.post("/{model_id}/download", response_model=DownloadProgressResponse)
async def download_model(
    model_id: str,
    request: DownloadRequest,
    background_tasks: BackgroundTasks,
):
    """Start downloading a model."""
    from visionbox.model_hub import model_registry, ModelDownloader
    from visionbox.model_hub.downloader import DownloadStatus
    
    model = model_registry.get(model_id)
    if not model:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    
    # Check if already downloading
    if model_id in _active_downloads:
        current = _active_downloads[model_id]
        if current.status == "downloading":
            return current
    
    # Initialize progress
    progress = DownloadProgressResponse(
        model_id=model_id,
        status="pending",
        progress=0.0,
        downloaded_bytes=0,
        total_bytes=0,
        speed_bps=0.0,
        eta_seconds=0.0,
    )
    _active_downloads[model_id] = progress
    
    # Start download in background
    async def do_download():
        downloader = ModelDownloader()
        
        def on_progress(p):
            _active_downloads[model_id] = DownloadProgressResponse(
                model_id=model_id,
                status=p.status.value,
                progress=p.progress,
                downloaded_bytes=p.downloaded_bytes,
                total_bytes=p.total_bytes,
                speed_bps=p.speed_bps,
                eta_seconds=p.eta_seconds,
                error=p.error,
            )
        
        await downloader.download(
            model_id,
            variant=request.variant,
            force=request.force,
            on_progress=on_progress,
        )
    
    background_tasks.add_task(do_download)
    
    return progress


@router.get("/{model_id}/download/status", response_model=DownloadProgressResponse)
async def get_download_status(model_id: str):
    """Get download progress for a model."""
    if model_id not in _active_downloads:
        # Check if already downloaded
        from visionbox.model_hub import model_registry
        model = model_registry.get(model_id)
        
        if model and model.is_downloaded:
            return DownloadProgressResponse(
                model_id=model_id,
                status="completed",
                progress=1.0,
                downloaded_bytes=0,
                total_bytes=0,
                speed_bps=0.0,
                eta_seconds=0.0,
            )
        
        raise HTTPException(status_code=404, detail="No active download for this model")
    
    return _active_downloads[model_id]


@router.delete("/{model_id}")
async def delete_model(model_id: str):
    """Delete a downloaded model."""
    from pathlib import Path
    from visionbox.model_hub import model_registry
    from visionbox.core import get_settings
    
    settings = get_settings()
    model_registry.set_cache_dir(settings.inference.models_dir)
    
    model = model_registry.get(model_id)
    if not model:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    
    if not model.is_downloaded or not model.local_path:
        raise HTTPException(status_code=400, detail="Model not downloaded")
    
    path = Path(model.local_path)
    if path.exists():
        path.unlink()
    
    model_registry.update_status(model_id, False, None)
    
    return {"message": f"Model {model_id} deleted"}


@router.post("/pull-defaults")
async def pull_default_models(background_tasks: BackgroundTasks):
    """Download all default models in background."""
    from visionbox.model_hub import model_registry, ModelDownloader
    
    async def do_download_all():
        downloader = ModelDownloader()
        await downloader.download_all_defaults()
    
    background_tasks.add_task(do_download_all)
    
    return {
        "message": "Started downloading default models",
        "models": list(model_registry._models.keys()),
    }
