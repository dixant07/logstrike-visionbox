"""
Pipeline Management Routes
"""

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

from visionbox.db import DatabaseSession, Pipeline, PipelineStage, PipelineStatus
from visionbox.pipeline import PipelineRunner

# Pipeline manager singleton
_pipeline_runners: Dict[str, PipelineRunner] = {}

router = APIRouter()


# =============================================================================
# SCHEMAS
# =============================================================================

class StageDeploymentConfig(BaseModel):
    primary: str = "edge"
    edge_config: Optional[Dict[str, Any]] = None
    cloud_offload: Optional[Dict[str, Any]] = None


class PipelineStageCreate(BaseModel):
    name: str
    model: str
    variant: Optional[str] = None
    depends_on: List[str] = []
    parallel_group: Optional[str] = None
    config: Optional[Dict[str, Any]] = None
    deployment: Optional[StageDeploymentConfig] = None


class PipelineInputConfig(BaseModel):
    type: str = "rtsp"
    uri: Optional[str] = None
    camera_id: Optional[str] = None
    fps: int = 15
    resolution: Optional[List[int]] = None


class PipelineOutputConfig(BaseModel):
    type: str
    connection: Optional[str] = None
    events: Optional[List[str]] = None


class PipelineCreate(BaseModel):
    name: str = Field(..., pattern=r'^[a-z0-9_-]+$')
    version: str = "1.0"
    deployment_mode: str = "edge_first"
    input: PipelineInputConfig
    stages: List[PipelineStageCreate]
    output: Optional[List[PipelineOutputConfig]] = None


class PipelineStageResponse(BaseModel):
    id: str
    name: str
    model_id: Optional[str]
    order: int
    parallel_group: Optional[str]
    edge_device: str
    edge_engine: str
    edge_precision: str
    cloud_offload_enabled: bool
    avg_latency_ms: float
    
    class Config:
        from_attributes = True


class PipelineResponse(BaseModel):
    id: str
    name: str
    version: str
    status: str
    deployment_mode: str
    input_config: Dict[str, Any]
    output_config: Optional[Dict[str, Any]]
    created_at: datetime
    updated_at: datetime
    started_at: Optional[datetime]
    stopped_at: Optional[datetime]
    frames_processed: int
    error_message: Optional[str]
    stages: List[PipelineStageResponse] = []
    
    class Config:
        from_attributes = True


class PipelineListResponse(BaseModel):
    items: List[PipelineResponse]
    next_page_token: Optional[str] = None
    total_count: int


class PipelineMetricsResponse(BaseModel):
    pipeline_id: str
    window: str
    fps: float
    latency_p50_ms: float
    latency_p99_ms: float
    gpu_utilization: float
    memory_used_mb: float
    frames_processed: int
    errors: int
    stage_metrics: List[Dict[str, Any]]


class OffloadToggleRequest(BaseModel):
    enabled: bool
    trigger: Optional[str] = None


# =============================================================================
# ROUTES
# =============================================================================

@router.get("", response_model=PipelineListResponse)
async def list_pipelines(
    status: Optional[str] = None,
    page_size: int = 50,
    page_token: Optional[str] = None,
):
    """List all pipelines."""
    with DatabaseSession() as session:
        query = session.query(Pipeline)
        
        if status and status != "all":
            query = query.filter(Pipeline.status == status)
        
        total = query.count()
        pipelines = query.limit(page_size).all()
        
        return PipelineListResponse(
            items=[PipelineResponse.model_validate(p) for p in pipelines],
            total_count=total,
        )


@router.post("", response_model=PipelineResponse, status_code=status.HTTP_201_CREATED)
async def create_pipeline(pipeline: PipelineCreate):
    """Create a new pipeline."""
    with DatabaseSession() as session:
        # Check for duplicate name
        existing = session.query(Pipeline).filter(Pipeline.name == pipeline.name).first()
        if existing:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Pipeline with name '{pipeline.name}' already exists"
            )
        
        # Create pipeline
        db_pipeline = Pipeline(
            name=pipeline.name,
            version=pipeline.version,
            deployment_mode=pipeline.deployment_mode,
            input_config=pipeline.input.model_dump(),
            output_config=[o.model_dump() for o in pipeline.output] if pipeline.output else None,
        )
        session.add(db_pipeline)
        session.flush()
        
        # Create stages
        for i, stage in enumerate(pipeline.stages):
            db_stage = PipelineStage(
                pipeline_id=db_pipeline.id,
                name=stage.name,
                order=i,
                parallel_group=stage.parallel_group,
                model_config=stage.config,
                depends_on=stage.depends_on,
            )
            if stage.deployment:
                db_stage.cloud_offload_enabled = stage.deployment.cloud_offload.get("enabled", False) if stage.deployment.cloud_offload else False
            session.add(db_stage)
        
        session.commit()
        session.refresh(db_pipeline)
        
        return PipelineResponse.model_validate(db_pipeline)


@router.get("/{pipeline_id}", response_model=PipelineResponse)
async def get_pipeline(pipeline_id: str):
    """Get pipeline details."""
    with DatabaseSession() as session:
        pipeline = session.query(Pipeline).filter(
            (Pipeline.id == pipeline_id) | (Pipeline.name == pipeline_id)
        ).first()
        
        if not pipeline:
            raise HTTPException(status_code=404, detail="Pipeline not found")
        
        return PipelineResponse.model_validate(pipeline)


@router.put("/{pipeline_id}", response_model=PipelineResponse)
async def update_pipeline(pipeline_id: str, pipeline: PipelineCreate):
    """Update pipeline configuration. Pipeline must be stopped first."""
    with DatabaseSession() as session:
        db_pipeline = session.query(Pipeline).filter(
            (Pipeline.id == pipeline_id) | (Pipeline.name == pipeline_id)
        ).first()
        
        if not db_pipeline:
            raise HTTPException(status_code=404, detail="Pipeline not found")
        
        if db_pipeline.status == PipelineStatus.RUNNING:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Pipeline is running. Stop it first."
            )
        
        # Update fields
        db_pipeline.version = pipeline.version
        db_pipeline.deployment_mode = pipeline.deployment_mode
        db_pipeline.input_config = pipeline.input.model_dump()
        db_pipeline.output_config = [o.model_dump() for o in pipeline.output] if pipeline.output else None
        
        session.commit()
        session.refresh(db_pipeline)
        
        return PipelineResponse.model_validate(db_pipeline)


@router.delete("/{pipeline_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_pipeline(pipeline_id: str):
    """Delete a pipeline. Must be stopped first."""
    with DatabaseSession() as session:
        pipeline = session.query(Pipeline).filter(
            (Pipeline.id == pipeline_id) | (Pipeline.name == pipeline_id)
        ).first()
        
        if not pipeline:
            raise HTTPException(status_code=404, detail="Pipeline not found")
        
        if pipeline.status == PipelineStatus.RUNNING:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Pipeline is running. Stop it first."
            )
        
        session.delete(pipeline)
        session.commit()


@router.post("/{pipeline_id}/start", response_model=PipelineResponse)
async def start_pipeline(pipeline_id: str):
    """Start a pipeline."""
    global _pipeline_runners
    
    with DatabaseSession() as session:
        pipeline = session.query(Pipeline).filter(
            (Pipeline.id == pipeline_id) | (Pipeline.name == pipeline_id)
        ).first()
        
        if not pipeline:
            raise HTTPException(status_code=404, detail="Pipeline not found")
        
        actual_id = pipeline.id
        
        if pipeline.status == PipelineStatus.RUNNING:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Pipeline is already running"
            )
    
    # Create and start the pipeline runner
    runner = PipelineRunner(actual_id)
    if not runner.load():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load pipeline configuration"
        )
    
    # Start async (will update DB status internally)
    success = await runner.start()
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to start pipeline"
        )
    
    _pipeline_runners[actual_id] = runner
    
    # Return updated pipeline
    with DatabaseSession() as session:
        pipeline = session.query(Pipeline).filter(Pipeline.id == actual_id).first()
        return PipelineResponse.model_validate(pipeline)


@router.post("/{pipeline_id}/stop", response_model=PipelineResponse)
async def stop_pipeline(pipeline_id: str, graceful: bool = True, timeout_seconds: int = 30):
    """Stop a pipeline."""
    global _pipeline_runners
    
    with DatabaseSession() as session:
        pipeline = session.query(Pipeline).filter(
            (Pipeline.id == pipeline_id) | (Pipeline.name == pipeline_id)
        ).first()
        
        if not pipeline:
            raise HTTPException(status_code=404, detail="Pipeline not found")
        
        actual_id = pipeline.id
        
        if pipeline.status != PipelineStatus.RUNNING:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Pipeline is not running"
            )
    
    # Stop the pipeline runner
    runner = _pipeline_runners.get(actual_id)
    if runner:
        await runner.stop(graceful=graceful, timeout=float(timeout_seconds))
        del _pipeline_runners[actual_id]
    else:
        # No runner found, just update DB status
        with DatabaseSession() as session:
            pipeline = session.query(Pipeline).filter(Pipeline.id == actual_id).first()
            if pipeline:
                pipeline.status = PipelineStatus.STOPPED
                pipeline.stopped_at = datetime.utcnow()
                session.commit()
    
    # Return updated pipeline
    with DatabaseSession() as session:
        pipeline = session.query(Pipeline).filter(Pipeline.id == actual_id).first()
        return PipelineResponse.model_validate(pipeline)


@router.get("/{pipeline_id}/metrics", response_model=PipelineMetricsResponse)
async def get_pipeline_metrics(pipeline_id: str, window: str = "5m"):
    """Get pipeline metrics."""
    # TODO: Query actual metrics from Redis/TimescaleDB
    return PipelineMetricsResponse(
        pipeline_id=pipeline_id,
        window=window,
        fps=14.8,
        latency_p50_ms=45.2,
        latency_p99_ms=89.5,
        gpu_utilization=65.0,
        memory_used_mb=24576,
        frames_processed=12456,
        errors=0,
        stage_metrics=[
            {"stage_name": "detection", "latency_ms": 23.5, "offloaded_to_cloud": False},
            {"stage_name": "tracking", "latency_ms": 21.7, "offloaded_to_cloud": False},
        ]
    )


@router.post("/{pipeline_id}/stages/{stage_id}/offload")
async def toggle_stage_offload(
    pipeline_id: str,
    stage_id: str,
    request: OffloadToggleRequest,
):
    """Toggle cloud offload for a specific stage."""
    with DatabaseSession() as session:
        stage = session.query(PipelineStage).filter(
            PipelineStage.pipeline_id == pipeline_id,
            (PipelineStage.id == stage_id) | (PipelineStage.name == stage_id)
        ).first()
        
        if not stage:
            raise HTTPException(status_code=404, detail="Stage not found")
        
        stage.cloud_offload_enabled = request.enabled
        stage.cloud_offload_trigger = request.trigger
        session.commit()
        
        return {"message": f"Cloud offload {'enabled' if request.enabled else 'disabled'} for stage {stage_id}"}
