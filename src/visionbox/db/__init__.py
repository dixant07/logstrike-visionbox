"""
VisionBox AI Platform - Database Package

Provides database connectivity and ORM models.
"""

from .models import (
    Base,
    # Enums
    PipelineStatus,
    DeploymentMode,
    CameraStatus,
    CameraType,
    ModelType,
    InferenceEngine,
    Precision,
    EventSeverity,
    ZoneType,
    # Core Entities
    Pipeline,
    PipelineStage,
    Camera,
    Zone,
    Model,
    # Events
    Event,
    AlertRule,
    # Analytics
    ObjectCount,
    DwellTime,
    Trajectory,
    HeatmapData,
    # Configuration
    SystemConfig,
    CloudConfig,
    IndustryConfig,
    # Audit
    AuditLog,
    # Helpers
    init_db,
    seed_models,
    seed_industry_configs,
)

from .session import (
    get_engine,
    get_session,
    get_async_session,
    DatabaseSession,
)

__all__ = [
    # Base
    "Base",
    # Enums
    "PipelineStatus",
    "DeploymentMode", 
    "CameraStatus",
    "CameraType",
    "ModelType",
    "InferenceEngine",
    "Precision",
    "EventSeverity",
    "ZoneType",
    # Core
    "Pipeline",
    "PipelineStage",
    "Camera",
    "Zone",
    "Model",
    # Events
    "Event",
    "AlertRule",
    # Analytics
    "ObjectCount",
    "DwellTime",
    "Trajectory",
    "HeatmapData",
    # Config
    "SystemConfig",
    "CloudConfig",
    "IndustryConfig",
    # Audit
    "AuditLog",
    # Session
    "get_engine",
    "get_session",
    "get_async_session",
    "DatabaseSession",
    # Helpers
    "init_db",
    "seed_models",
    "seed_industry_configs",
]
