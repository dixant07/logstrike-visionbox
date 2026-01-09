"""
Health Check Routes
"""

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from typing import Dict, List, Optional
from datetime import datetime

from visionbox import __version__

router = APIRouter()


class ComponentStatus(BaseModel):
    status: str  # healthy, degraded, unhealthy
    message: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    uptime_seconds: int
    version: str
    components: Dict[str, ComponentStatus]


class GpuDevice(BaseModel):
    id: int
    name: str
    memory_total_mb: int
    memory_used_mb: int
    utilization_percent: float
    temperature_c: int
    power_watts: float


class GpuStatusResponse(BaseModel):
    device_count: int
    devices: List[GpuDevice]


class ModelStatusResponse(BaseModel):
    model_id: str
    variant: Optional[str]
    status: str  # loaded, loading, unloaded, error
    device: Optional[str]
    memory_mb: Optional[int]
    requests_processed: int
    avg_latency_ms: float


# Track startup time
_startup_time = datetime.utcnow()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """System health check."""
    uptime = (datetime.utcnow() - _startup_time).total_seconds()
    
    # TODO: Actually check components
    components = {
        "database": ComponentStatus(status="healthy"),
        "redis": ComponentStatus(status="healthy"),
        "inference": ComponentStatus(status="healthy"),
    }
    
    overall_status = "healthy"
    if any(c.status == "unhealthy" for c in components.values()):
        overall_status = "unhealthy"
    elif any(c.status == "degraded" for c in components.values()):
        overall_status = "degraded"
    
    return HealthResponse(
        status=overall_status,
        uptime_seconds=int(uptime),
        version=__version__,
        components=components,
    )


@router.get("/health/gpu", response_model=GpuStatusResponse)
async def gpu_status():
    """GPU status and utilization."""
    # TODO: Actually query GPU status via nvidia-smi or pynvml
    return GpuStatusResponse(
        device_count=1,
        devices=[
            GpuDevice(
                id=0,
                name="NVIDIA Jetson AGX Orin",
                memory_total_mb=65536,
                memory_used_mb=8192,
                utilization_percent=45.0,
                temperature_c=52,
                power_watts=35.0,
            )
        ]
    )


@router.get("/health/models", response_model=List[ModelStatusResponse])
async def model_status():
    """Model loading status."""
    # TODO: Actually query model status from inference engine
    return [
        ModelStatusResponse(
            model_id="rf-detr-default",
            variant="rf-detr-large",
            status="loaded",
            device="cuda:0",
            memory_mb=8192,
            requests_processed=12456,
            avg_latency_ms=23.5,
        ),
        ModelStatusResponse(
            model_id="sam2-default",
            variant="sam2-base-plus",
            status="loaded",
            device="cuda:0",
            memory_mb=12288,
            requests_processed=12456,
            avg_latency_ms=45.2,
        ),
    ]
