"""
Configuration Routes
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

from visionbox.db import DatabaseSession, Model, CloudConfig as CloudConfigModel, IndustryConfig

router = APIRouter()


# =============================================================================
# SCHEMAS
# =============================================================================

class ModelInfo(BaseModel):
    id: str
    name: str
    type: str
    variants: List[str]
    edge_optimized: bool
    gpu_memory_mb: Optional[int]


class ModelConfigResponse(BaseModel):
    model_id: str
    variant: Optional[str]
    engine: Optional[str]
    precision: Optional[str]
    device: Optional[str]
    parameters: Dict[str, Any]


class ModelConfigUpdate(BaseModel):
    precision: Optional[str] = None
    device: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None


class CloudConfigResponse(BaseModel):
    enabled: bool
    provider: Optional[str]
    region: Optional[str]
    default_instance: Optional[str]
    max_concurrent_requests: int
    timeout_seconds: int
    is_healthy: bool


class CloudConfigUpdate(BaseModel):
    enabled: Optional[bool] = None
    provider: Optional[str] = None
    region: Optional[str] = None
    default_instance: Optional[str] = None
    max_concurrent_requests: Optional[int] = None
    timeout_seconds: Optional[int] = None


class IndustryConfigResponse(BaseModel):
    industry_id: str
    name: Optional[str]
    description: Optional[str]
    detection_classes: List[str]
    zone_templates: List[Dict[str, Any]]
    alert_templates: List[Dict[str, Any]]
    dashboard_widgets: List[str]


# =============================================================================
# ROUTES
# =============================================================================

@router.get("/models", response_model=List[ModelInfo])
async def list_models():
    """List available models."""
    with DatabaseSession() as session:
        models = session.query(Model).all()
        
        return [
            ModelInfo(
                id=m.id,
                name=m.name,
                type=m.type.value if hasattr(m.type, 'value') else str(m.type),
                variants=[m.variant] if m.variant else [],
                edge_optimized=m.edge_optimized or False,
                gpu_memory_mb=m.gpu_memory_mb,
            )
            for m in models
        ]


@router.get("/models/{model_id}", response_model=ModelConfigResponse)
async def get_model_config(model_id: str):
    """Get model configuration."""
    with DatabaseSession() as session:
        model = session.query(Model).filter(Model.id == model_id).first()
        
        if not model:
            raise HTTPException(status_code=404, detail="Model not found")
        
        return ModelConfigResponse(
            model_id=model.id,
            variant=model.variant,
            engine=model.supported_engines[0] if model.supported_engines else None,
            precision=model.supported_precisions[0] if model.supported_precisions else None,
            device="cuda:0",
            parameters=model.default_config or {},
        )


@router.patch("/models/{model_id}", response_model=ModelConfigResponse)
async def update_model_config(model_id: str, update: ModelConfigUpdate):
    """Update model configuration."""
    with DatabaseSession() as session:
        model = session.query(Model).filter(Model.id == model_id).first()
        
        if not model:
            raise HTTPException(status_code=404, detail="Model not found")
        
        if update.parameters:
            current_config = model.default_config or {}
            current_config.update(update.parameters)
            model.default_config = current_config
        
        session.commit()
        
        return ModelConfigResponse(
            model_id=model.id,
            variant=model.variant,
            engine=model.supported_engines[0] if model.supported_engines else None,
            precision=update.precision or (model.supported_precisions[0] if model.supported_precisions else None),
            device=update.device or "cuda:0",
            parameters=model.default_config or {},
        )


@router.get("/cloud", response_model=CloudConfigResponse)
async def get_cloud_config():
    """Get cloud offload configuration."""
    with DatabaseSession() as session:
        config = session.query(CloudConfigModel).first()
        
        if not config:
            return CloudConfigResponse(
                enabled=False,
                provider=None,
                region=None,
                default_instance=None,
                max_concurrent_requests=10,
                timeout_seconds=30,
                is_healthy=False,
            )
        
        return CloudConfigResponse(
            enabled=config.is_enabled,
            provider=config.provider,
            region=config.region,
            default_instance=config.default_instance,
            max_concurrent_requests=config.max_concurrent_requests,
            timeout_seconds=config.timeout_seconds,
            is_healthy=config.is_healthy,
        )


@router.put("/cloud", response_model=CloudConfigResponse)
async def update_cloud_config(update: CloudConfigUpdate):
    """Update cloud offload configuration."""
    with DatabaseSession() as session:
        config = session.query(CloudConfigModel).first()
        
        if not config:
            config = CloudConfigModel()
            session.add(config)
        
        if update.enabled is not None:
            config.is_enabled = update.enabled
        if update.provider:
            config.provider = update.provider
        if update.region:
            config.region = update.region
        if update.default_instance:
            config.default_instance = update.default_instance
        if update.max_concurrent_requests:
            config.max_concurrent_requests = update.max_concurrent_requests
        if update.timeout_seconds:
            config.timeout_seconds = update.timeout_seconds
        
        session.commit()
        session.refresh(config)
        
        return CloudConfigResponse(
            enabled=config.is_enabled,
            provider=config.provider,
            region=config.region,
            default_instance=config.default_instance,
            max_concurrent_requests=config.max_concurrent_requests,
            timeout_seconds=config.timeout_seconds,
            is_healthy=config.is_healthy,
        )


@router.get("/industry/{industry_id}", response_model=IndustryConfigResponse)
async def get_industry_config(industry_id: str):
    """Get industry-specific configuration."""
    with DatabaseSession() as session:
        config = session.query(IndustryConfig).filter(
            IndustryConfig.industry_id == industry_id
        ).first()
        
        if not config:
            raise HTTPException(status_code=404, detail=f"Industry '{industry_id}' not found")
        
        return IndustryConfigResponse(
            industry_id=config.industry_id,
            name=config.name,
            description=config.description,
            detection_classes=config.detection_classes or [],
            zone_templates=config.zone_templates or [],
            alert_templates=config.alert_templates or [],
            dashboard_widgets=config.dashboard_widgets or [],
        )
