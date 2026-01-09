"""
VisionBox API - Tasks Routes

Endpoints for background task management.
"""

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from datetime import datetime

from visionbox.auth import require_auth, User

router = APIRouter()


# =============================================================================
# SCHEMAS
# =============================================================================

class TaskRequest(BaseModel):
    """Base task request."""
    pass


class ModelDownloadRequest(TaskRequest):
    model_id: str
    variant: Optional[str] = None
    force: bool = False


class BatchDetectRequest(TaskRequest):
    image_paths: List[str]
    model_id: str = "rf-detr"
    confidence_threshold: float = 0.5


class BatchEmbedRequest(TaskRequest):
    image_paths: List[str]
    model_id: str = "siglip"


class ReportRequest(TaskRequest):
    pipeline_id: str
    start_date: str
    end_date: str
    report_type: str = "summary"


class ExportRequest(TaskRequest):
    pipeline_id: Optional[str] = None
    export_format: str = "csv"
    data_type: str = "events"
    start_date: Optional[str] = None
    end_date: Optional[str] = None


class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    progress: Optional[float] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None


class TaskSubmittedResponse(BaseModel):
    task_id: str
    task_name: str
    status: str = "pending"


# =============================================================================
# TASK STATUS
# =============================================================================

@router.get("/{task_id}", response_model=TaskStatusResponse)
async def get_task_status(task_id: str):
    """Get the status of a background task."""
    from visionbox.workers.celery_app import celery_app
    
    result = celery_app.AsyncResult(task_id)
    
    response = TaskStatusResponse(
        task_id=task_id,
        status=result.status,
    )
    
    if result.status == "PENDING":
        response.status = "pending"
    elif result.status == "STARTED":
        response.status = "running"
    elif result.status in ("DOWNLOADING", "PROCESSING", "BUILDING", "GENERATING", "EXPORTING", "CLUSTERING"):
        response.status = "running"
        info = result.info or {}
        response.progress = info.get("progress", 0)
    elif result.status == "SUCCESS":
        response.status = "completed"
        response.result = result.result
        response.progress = 1.0
    elif result.status == "FAILURE":
        response.status = "failed"
        response.error = str(result.result)
    elif result.status == "REVOKED":
        response.status = "cancelled"
    
    return response


@router.delete("/{task_id}")
async def cancel_task(
    task_id: str,
    user: User = Depends(require_auth()),
):
    """Cancel a running task."""
    from visionbox.workers.celery_app import celery_app
    
    celery_app.control.revoke(task_id, terminate=True)
    
    return {"message": f"Task {task_id} cancellation requested"}


# =============================================================================
# MODEL TASKS
# =============================================================================

@router.post("/models/download", response_model=TaskSubmittedResponse)
async def submit_model_download(
    request: ModelDownloadRequest,
    user: User = Depends(require_auth()),
):
    """Submit a model download task."""
    from visionbox.workers.tasks.model_tasks import download_model
    
    task = download_model.delay(
        model_id=request.model_id,
        variant=request.variant,
        force=request.force,
    )
    
    return TaskSubmittedResponse(
        task_id=task.id,
        task_name="model_download",
    )


@router.post("/models/build-engine", response_model=TaskSubmittedResponse)
async def submit_engine_build(
    model_id: str,
    precision: str = "fp16",
    user: User = Depends(require_auth()),
):
    """Submit a TensorRT engine build task."""
    from visionbox.workers.tasks.model_tasks import build_tensorrt_engine
    
    task = build_tensorrt_engine.delay(
        model_id=model_id,
        precision=precision,
    )
    
    return TaskSubmittedResponse(
        task_id=task.id,
        task_name="engine_build",
    )


@router.post("/models/download-all", response_model=TaskSubmittedResponse)
async def submit_download_all(user: User = Depends(require_auth())):
    """Submit task to download all default models."""
    from visionbox.workers.tasks.model_tasks import download_all_models
    
    task = download_all_models.delay()
    
    return TaskSubmittedResponse(
        task_id=task.id,
        task_name="download_all_models",
    )


# =============================================================================
# INFERENCE TASKS
# =============================================================================

@router.post("/inference/batch-detect", response_model=TaskSubmittedResponse)
async def submit_batch_detection(
    request: BatchDetectRequest,
    user: User = Depends(require_auth()),
):
    """Submit a batch detection task."""
    from visionbox.workers.tasks.inference_tasks import batch_detect
    
    task = batch_detect.delay(
        image_paths=request.image_paths,
        model_id=request.model_id,
        confidence_threshold=request.confidence_threshold,
    )
    
    return TaskSubmittedResponse(
        task_id=task.id,
        task_name="batch_detect",
    )


@router.post("/inference/batch-embed", response_model=TaskSubmittedResponse)
async def submit_batch_embedding(
    request: BatchEmbedRequest,
    user: User = Depends(require_auth()),
):
    """Submit a batch embedding task."""
    from visionbox.workers.tasks.inference_tasks import batch_embed
    
    task = batch_embed.delay(
        image_paths=request.image_paths,
        model_id=request.model_id,
    )
    
    return TaskSubmittedResponse(
        task_id=task.id,
        task_name="batch_embed",
    )


# =============================================================================
# ANALYTICS TASKS
# =============================================================================

@router.post("/analytics/report", response_model=TaskSubmittedResponse)
async def submit_report_generation(
    request: ReportRequest,
    user: User = Depends(require_auth()),
):
    """Submit a report generation task."""
    from visionbox.workers.tasks.analytics_tasks import generate_report
    
    task = generate_report.delay(
        pipeline_id=request.pipeline_id,
        start_date=request.start_date,
        end_date=request.end_date,
        report_type=request.report_type,
    )
    
    return TaskSubmittedResponse(
        task_id=task.id,
        task_name="generate_report",
    )


@router.post("/analytics/export", response_model=TaskSubmittedResponse)
async def submit_data_export(
    request: ExportRequest,
    user: User = Depends(require_auth()),
):
    """Submit a data export task."""
    from visionbox.workers.tasks.analytics_tasks import export_data
    
    task = export_data.delay(
        pipeline_id=request.pipeline_id,
        export_format=request.export_format,
        data_type=request.data_type,
        start_date=request.start_date,
        end_date=request.end_date,
    )
    
    return TaskSubmittedResponse(
        task_id=task.id,
        task_name="export_data",
    )
