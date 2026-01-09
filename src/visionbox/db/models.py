"""
VisionBox AI Platform - Database Schema

SQLAlchemy models for edge-first AI vision platform.
Supports SQLite (edge) and PostgreSQL/TimescaleDB (cloud).
"""

from datetime import datetime
from enum import Enum as PyEnum
from typing import Optional, List, Dict, Any
from uuid import uuid4

from sqlalchemy import (
    Column, String, Integer, Float, Boolean, DateTime, Text,
    ForeignKey, JSON, Enum, Index, UniqueConstraint, CheckConstraint,
    event, func
)
from sqlalchemy.dialects.postgresql import UUID, JSONB, ARRAY
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship, backref
from sqlalchemy.ext.hybrid import hybrid_property

Base = declarative_base()


# =============================================================================
# ENUMS
# =============================================================================

class PipelineStatus(str, PyEnum):
    CREATED = "created"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"


class DeploymentMode(str, PyEnum):
    EDGE_FIRST = "edge_first"
    EDGE_ONLY = "edge_only"
    CLOUD_FIRST = "cloud_first"
    HYBRID = "hybrid"


class CameraStatus(str, PyEnum):
    ONLINE = "online"
    OFFLINE = "offline"
    CONNECTING = "connecting"
    ERROR = "error"


class CameraType(str, PyEnum):
    RTSP = "rtsp"
    HTTP = "http"
    USB = "usb"
    FILE = "file"


class ModelType(str, PyEnum):
    DETECTION = "detection"
    TRACKING = "tracking"
    EMBEDDING = "embedding"
    VLM = "vlm"
    CUSTOM = "custom"


class InferenceEngine(str, PyEnum):
    TENSORRT = "tensorrt"
    ONNX = "onnx"
    PYTORCH = "pytorch"
    LLAMA_CPP = "llama.cpp"


class Precision(str, PyEnum):
    FP32 = "fp32"
    FP16 = "fp16"
    INT8 = "int8"
    Q4_K_M = "q4_k_m"


class EventSeverity(str, PyEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class ZoneType(str, PyEnum):
    ROI = "roi"
    EXCLUSION = "exclusion"
    TRIPWIRE = "tripwire"
    QUEUE = "queue"
    ENTRANCE = "entrance"
    EXIT = "exit"


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def generate_uuid():
    return str(uuid4())


# =============================================================================
# CORE ENTITIES
# =============================================================================

class Pipeline(Base):
    """Main pipeline configuration and state."""
    __tablename__ = "pipelines"
    
    id = Column(String(36), primary_key=True, default=generate_uuid)
    name = Column(String(128), unique=True, nullable=False, index=True)
    version = Column(String(16), default="1.0")
    
    status = Column(Enum(PipelineStatus), default=PipelineStatus.CREATED, index=True)
    deployment_mode = Column(Enum(DeploymentMode), default=DeploymentMode.EDGE_FIRST)
    
    # Configuration stored as JSON for flexibility
    input_config = Column(JSON, nullable=False)  # Input source configuration
    output_config = Column(JSON)  # Output destinations
    
    # Error tracking
    error_message = Column(Text)
    error_count = Column(Integer, default=0)
    last_error_at = Column(DateTime)
    
    # Metrics
    frames_processed = Column(Integer, default=0)
    last_frame_at = Column(DateTime)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    started_at = Column(DateTime)
    stopped_at = Column(DateTime)
    
    # Relationships
    stages = relationship("PipelineStage", back_populates="pipeline", 
                         cascade="all, delete-orphan", order_by="PipelineStage.order")
    camera = relationship("Camera", back_populates="pipelines")
    camera_id = Column(String(36), ForeignKey("cameras.id"))
    
    __table_args__ = (
        Index("idx_pipeline_status_name", "status", "name"),
    )


class PipelineStage(Base):
    """Individual stage within a pipeline."""
    __tablename__ = "pipeline_stages"
    
    id = Column(String(36), primary_key=True, default=generate_uuid)
    pipeline_id = Column(String(36), ForeignKey("pipelines.id", ondelete="CASCADE"), 
                        nullable=False, index=True)
    
    name = Column(String(64), nullable=False)
    order = Column(Integer, nullable=False)  # Execution order
    parallel_group = Column(String(64))  # Stages in same group run in parallel
    
    # Model configuration
    model_id = Column(String(36), ForeignKey("models.id"))
    model_config = Column(JSON)  # Stage-specific model config overrides
    
    # Edge deployment config
    edge_device = Column(String(32), default="cuda:0")
    edge_engine = Column(Enum(InferenceEngine), default=InferenceEngine.TENSORRT)
    edge_precision = Column(Enum(Precision), default=Precision.FP16)
    edge_max_batch = Column(Integer, default=1)
    
    # Cloud offload config
    cloud_offload_enabled = Column(Boolean, default=False)
    cloud_offload_trigger = Column(String(256))  # Condition expression
    cloud_provider = Column(String(32))  # gcp, aws, azure
    cloud_instance = Column(String(64))
    cloud_precision = Column(Enum(Precision))
    
    # Dependencies (stored as JSON array of stage names)
    depends_on = Column(JSON, default=list)
    
    # Custom script for "custom" model type
    script_path = Column(String(512))
    
    # Runtime metrics
    avg_latency_ms = Column(Float, default=0.0)
    requests_processed = Column(Integer, default=0)
    cloud_requests = Column(Integer, default=0)  # Requests offloaded to cloud
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    pipeline = relationship("Pipeline", back_populates="stages")
    model = relationship("Model")
    
    __table_args__ = (
        UniqueConstraint("pipeline_id", "name", name="uq_pipeline_stage_name"),
        Index("idx_stage_pipeline_order", "pipeline_id", "order"),
    )


class Camera(Base):
    """Camera/video source configuration."""
    __tablename__ = "cameras"
    
    id = Column(String(36), primary_key=True, default=generate_uuid)
    name = Column(String(128), nullable=False, index=True)
    
    # Connection
    type = Column(Enum(CameraType), default=CameraType.RTSP)
    uri = Column(String(512), nullable=False)
    username = Column(String(64))
    password = Column(String(256))  # Should be encrypted
    
    # Status
    status = Column(Enum(CameraStatus), default=CameraStatus.OFFLINE, index=True)
    last_connected_at = Column(DateTime)
    last_frame_at = Column(DateTime)
    connection_errors = Column(Integer, default=0)
    
    # Stream properties
    resolution_width = Column(Integer)
    resolution_height = Column(Integer)
    fps = Column(Integer, default=15)
    
    # Location metadata
    site = Column(String(128), index=True)
    area = Column(String(128))
    position = Column(String(256))
    
    # Calibration (stored as JSON for flexibility)
    calibration = Column(JSON)  # homography_matrix, intrinsic_matrix, etc.
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    zones = relationship("Zone", back_populates="camera", cascade="all, delete-orphan")
    pipelines = relationship("Pipeline", back_populates="camera")
    
    __table_args__ = (
        Index("idx_camera_site_status", "site", "status"),
    )


class Zone(Base):
    """Monitoring zones within a camera view."""
    __tablename__ = "zones"
    
    id = Column(String(36), primary_key=True, default=generate_uuid)
    camera_id = Column(String(36), ForeignKey("cameras.id", ondelete="CASCADE"), 
                      nullable=False, index=True)
    
    name = Column(String(128), nullable=False)
    type = Column(Enum(ZoneType), default=ZoneType.ROI)
    
    # Polygon points as JSON array of {x, y} normalized coordinates
    polygon = Column(JSON, nullable=False)
    
    # Zone-specific settings
    direction = Column(String(16))  # in, out, both (for tripwire)
    max_count = Column(Integer)  # Alert if exceeded
    max_dwell_seconds = Column(Integer)  # Alert if exceeded
    
    # Zone status
    is_active = Column(Boolean, default=True)
    current_count = Column(Integer, default=0)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    camera = relationship("Camera", back_populates="zones")


class Model(Base):
    """AI model registry."""
    __tablename__ = "models"
    
    id = Column(String(36), primary_key=True, default=generate_uuid)
    name = Column(String(128), nullable=False, unique=True)
    type = Column(Enum(ModelType), nullable=False, index=True)
    
    # Version and variant
    version = Column(String(32))
    variant = Column(String(64))  # e.g., "rf-detr-large", "sam2-base-plus"
    
    # Model files
    model_path = Column(String(512))  # Path to model file
    config_path = Column(String(512))  # Path to config file
    
    # Optimization info
    edge_optimized = Column(Boolean, default=False)
    supported_engines = Column(JSON)  # List of supported inference engines
    supported_precisions = Column(JSON)  # List of supported precisions
    
    # Resource requirements
    gpu_memory_mb = Column(Integer)
    recommended_batch_size = Column(Integer, default=1)
    
    # Default configuration
    default_config = Column(JSON)
    
    # Status
    is_loaded = Column(Boolean, default=False)
    loaded_on_device = Column(String(32))
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


# =============================================================================
# EVENTS & ALERTS
# =============================================================================

class Event(Base):
    """System events and detections."""
    __tablename__ = "events"
    
    id = Column(String(36), primary_key=True, default=generate_uuid)
    
    # Event classification
    type = Column(String(64), nullable=False, index=True)
    severity = Column(Enum(EventSeverity), default=EventSeverity.INFO, index=True)
    
    # Source
    camera_id = Column(String(36), ForeignKey("cameras.id"), index=True)
    pipeline_id = Column(String(36), ForeignKey("pipelines.id"), index=True)
    zone_id = Column(String(36), ForeignKey("zones.id"), index=True)
    
    # Timing
    timestamp = Column(DateTime, nullable=False, index=True)
    frame_id = Column(String(64))
    
    # Event payload (flexible JSON structure)
    payload = Column(JSON)
    
    # Associated media
    thumbnail_path = Column(String(512))
    clip_path = Column(String(512))
    
    # Alert handling
    is_acknowledged = Column(Boolean, default=False)
    acknowledged_by = Column(String(128))
    acknowledged_at = Column(DateTime)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    camera = relationship("Camera")
    pipeline = relationship("Pipeline")
    zone = relationship("Zone")
    
    __table_args__ = (
        Index("idx_event_type_time", "type", "timestamp"),
        Index("idx_event_camera_time", "camera_id", "timestamp"),
        Index("idx_event_severity_ack", "severity", "is_acknowledged"),
    )


class AlertRule(Base):
    """Alert rule definitions."""
    __tablename__ = "alert_rules"
    
    id = Column(String(36), primary_key=True, default=generate_uuid)
    name = Column(String(128), nullable=False)
    
    # Rule status
    is_enabled = Column(Boolean, default=True)
    
    # Condition
    event_type = Column(String(64))
    zone_id = Column(String(36), ForeignKey("zones.id"))
    condition_expression = Column(Text)  # e.g., "count > 5 AND duration > 30"
    
    # Actions (JSON array)
    actions = Column(JSON, nullable=False)  # [{type: "webhook", target: "..."}, ...]
    
    # Rate limiting
    cooldown_seconds = Column(Integer, default=60)
    last_triggered_at = Column(DateTime)
    trigger_count = Column(Integer, default=0)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


# =============================================================================
# ANALYTICS (TIME-SERIES OPTIMIZED)
# =============================================================================

class ObjectCount(Base):
    """Time-series object counts for analytics."""
    __tablename__ = "object_counts"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    
    # Dimensions
    camera_id = Column(String(36), ForeignKey("cameras.id"), nullable=False, index=True)
    zone_id = Column(String(36), ForeignKey("zones.id"), index=True)
    object_class = Column(String(64), nullable=False, index=True)
    
    # Time bucket (for aggregation)
    time_bucket = Column(DateTime, nullable=False, index=True)
    granularity = Column(String(8), default="1m")  # 1m, 5m, 15m, 1h, 1d
    
    # Metrics
    count_avg = Column(Float)
    count_max = Column(Integer)
    count_min = Column(Integer)
    entry_count = Column(Integer, default=0)
    exit_count = Column(Integer, default=0)
    
    __table_args__ = (
        Index("idx_count_camera_time", "camera_id", "time_bucket"),
        Index("idx_count_zone_class_time", "zone_id", "object_class", "time_bucket"),
        # TimescaleDB hypertable would be created on this table
    )


class DwellTime(Base):
    """Dwell time records for analytics."""
    __tablename__ = "dwell_times"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    
    # Dimensions
    zone_id = Column(String(36), ForeignKey("zones.id"), nullable=False, index=True)
    track_id = Column(String(64), nullable=False)
    object_class = Column(String(64))
    
    # Timing
    entered_at = Column(DateTime, nullable=False, index=True)
    exited_at = Column(DateTime)
    dwell_seconds = Column(Float)
    
    __table_args__ = (
        Index("idx_dwell_zone_time", "zone_id", "entered_at"),
    )


class Trajectory(Base):
    """Object trajectory records."""
    __tablename__ = "trajectories"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    
    camera_id = Column(String(36), ForeignKey("cameras.id"), nullable=False, index=True)
    track_id = Column(String(64), nullable=False, index=True)
    object_class = Column(String(64))
    
    # Timing
    started_at = Column(DateTime, nullable=False, index=True)
    ended_at = Column(DateTime)
    duration_seconds = Column(Float)
    
    # Path points stored as JSON array of {x, y, t}
    path = Column(JSON)
    
    # Derived metrics
    total_distance = Column(Float)
    avg_speed = Column(Float)
    
    __table_args__ = (
        Index("idx_traj_camera_time", "camera_id", "started_at"),
    )


class HeatmapData(Base):
    """Pre-aggregated heatmap data."""
    __tablename__ = "heatmap_data"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    
    camera_id = Column(String(36), ForeignKey("cameras.id"), nullable=False, index=True)
    time_bucket = Column(DateTime, nullable=False, index=True)
    granularity = Column(String(8), default="1h")
    
    # Grid resolution and data
    resolution = Column(Integer, default=50)
    data = Column(JSON)  # 2D array of counts
    
    __table_args__ = (
        Index("idx_heatmap_camera_time", "camera_id", "time_bucket"),
    )


# =============================================================================
# SYSTEM CONFIGURATION
# =============================================================================

class SystemConfig(Base):
    """Key-value configuration store."""
    __tablename__ = "system_config"
    
    key = Column(String(128), primary_key=True)
    value = Column(JSON)
    description = Column(Text)
    is_secret = Column(Boolean, default=False)
    
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    updated_by = Column(String(128))


class CloudConfig(Base):
    """Cloud provider configuration."""
    __tablename__ = "cloud_config"
    
    id = Column(String(36), primary_key=True, default=generate_uuid)
    
    is_enabled = Column(Boolean, default=False)
    provider = Column(String(32))  # gcp, aws, azure
    region = Column(String(64))
    
    # Credentials reference (actual creds stored securely)
    credentials_type = Column(String(32))  # service_account, iam_role
    credentials_path = Column(String(512))
    
    # Connection settings
    default_instance = Column(String(64))
    max_concurrent_requests = Column(Integer, default=10)
    timeout_seconds = Column(Integer, default=30)
    
    # Status
    last_health_check = Column(DateTime)
    is_healthy = Column(Boolean, default=False)
    
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


# =============================================================================
# INDUSTRY PLUGINS
# =============================================================================

class IndustryConfig(Base):
    """Industry-specific configuration."""
    __tablename__ = "industry_configs"
    
    id = Column(String(36), primary_key=True, default=generate_uuid)
    industry_id = Column(String(32), unique=True, nullable=False)  # retail, manufacturing, etc.
    
    name = Column(String(128))
    description = Column(Text)
    
    # Default detection classes for this industry
    detection_classes = Column(JSON)
    
    # Default zone templates
    zone_templates = Column(JSON)
    
    # Alert templates
    alert_templates = Column(JSON)
    
    # Dashboard widget configuration
    dashboard_widgets = Column(JSON)
    
    # Custom analytics queries
    analytics_config = Column(JSON)
    
    is_active = Column(Boolean, default=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


# =============================================================================
# AUDIT LOG
# =============================================================================

class AuditLog(Base):
    """Audit trail for security and compliance."""
    __tablename__ = "audit_logs"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    
    # Actor
    user_id = Column(String(128), index=True)
    ip_address = Column(String(64))
    user_agent = Column(String(512))
    
    # Action
    action = Column(String(64), nullable=False, index=True)  # create, update, delete, access
    resource_type = Column(String(64), index=True)  # pipeline, camera, event, etc.
    resource_id = Column(String(36))
    
    # Details
    details = Column(JSON)
    
    __table_args__ = (
        Index("idx_audit_time_action", "timestamp", "action"),
        Index("idx_audit_user_time", "user_id", "timestamp"),
    )


# =============================================================================
# DATABASE INITIALIZATION HELPERS
# =============================================================================

def init_db(engine):
    """Initialize database with all tables."""
    Base.metadata.create_all(engine)


def seed_models(session):
    """Seed default model configurations."""
    default_models = [
        Model(
            id="rf-detr-default",
            name="RF-DETR",
            type=ModelType.DETECTION,
            variant="rf-detr-large",
            edge_optimized=True,
            supported_engines=["tensorrt", "onnx"],
            supported_precisions=["fp16", "int8"],
            gpu_memory_mb=8192,
            default_config={
                "confidence_threshold": 0.5,
                "nms_threshold": 0.4,
                "input_size": [640, 640]
            }
        ),
        Model(
            id="sam2-default",
            name="SAM2",
            type=ModelType.TRACKING,
            variant="sam2-base-plus",
            edge_optimized=True,
            supported_engines=["tensorrt", "onnx"],
            supported_precisions=["fp16", "int8"],
            gpu_memory_mb=12288,
            default_config={
                "max_age": 30,
                "min_hits": 3,
                "iou_threshold": 0.3
            }
        ),
        Model(
            id="siglip-default",
            name="SigLIP",
            type=ModelType.EMBEDDING,
            variant="siglip-so400m",
            edge_optimized=True,
            supported_engines=["onnx"],
            supported_precisions=["fp16", "int8"],
            gpu_memory_mb=4096,
            default_config={
                "embedding_dim": 768
            }
        ),
        Model(
            id="smolvlm2-default",
            name="SmolVLM2",
            type=ModelType.VLM,
            variant="smolvlm2-2b",
            edge_optimized=True,
            supported_engines=["llama.cpp", "pytorch"],
            supported_precisions=["fp16", "q4_k_m"],
            gpu_memory_mb=8192,
            default_config={
                "max_tokens": 128,
                "context_window": 2048,
                "temperature": 0.7
            }
        ),
    ]
    
    for model in default_models:
        existing = session.query(Model).filter_by(id=model.id).first()
        if not existing:
            session.add(model)
    
    session.commit()


def seed_industry_configs(session):
    """Seed industry-specific configurations."""
    industries = [
        IndustryConfig(
            industry_id="retail",
            name="Retail Analytics",
            description="Customer analytics for retail stores",
            detection_classes=["person", "shopping_cart", "basket", "product", "staff"],
            zone_templates=[
                {"type": "entrance", "name": "Store Entrance"},
                {"type": "queue", "name": "Checkout Queue"},
                {"type": "roi", "name": "Product Display"}
            ],
            alert_templates=[
                {"name": "Queue Too Long", "event_type": "queue_length", "threshold": 5},
                {"name": "Occupancy Limit", "event_type": "zone_count", "threshold": 50}
            ],
            dashboard_widgets=["customer_count", "queue_metrics", "heatmap", "dwell_time"]
        ),
        IndustryConfig(
            industry_id="manufacturing",
            name="Manufacturing Safety",
            description="Worker safety and compliance monitoring",
            detection_classes=["person", "forklift", "hardhat", "safety_vest", "gloves"],
            zone_templates=[
                {"type": "exclusion", "name": "Danger Zone"},
                {"type": "roi", "name": "Work Area"},
                {"type": "tripwire", "name": "Equipment Path"}
            ],
            alert_templates=[
                {"name": "PPE Violation", "event_type": "missing_ppe", "threshold": 1},
                {"name": "Zone Intrusion", "event_type": "zone_violation", "threshold": 1}
            ],
            dashboard_widgets=["worker_count", "safety_score", "violations", "equipment_tracking"]
        ),
        IndustryConfig(
            industry_id="surveillance",
            name="Security Surveillance",
            description="Perimeter and facility security",
            detection_classes=["person", "vehicle", "bag", "weapon"],
            zone_templates=[
                {"type": "tripwire", "name": "Perimeter"},
                {"type": "exclusion", "name": "Restricted Area"},
                {"type": "roi", "name": "Monitoring Zone"}
            ],
            alert_templates=[
                {"name": "Intrusion Detected", "event_type": "zone_violation", "severity": "critical"},
                {"name": "Loitering", "event_type": "dwell_exceeded", "threshold": 60}
            ],
            dashboard_widgets=["active_alerts", "intrusion_map", "camera_grid", "event_log"]
        ),
    ]
    
    for industry in industries:
        existing = session.query(IndustryConfig).filter_by(industry_id=industry.industry_id).first()
        if not existing:
            session.add(industry)
    
    session.commit()
