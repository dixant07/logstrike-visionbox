"""
VisionBox Configuration Management

Centralized configuration using Pydantic Settings.
Supports environment variables and YAML config files.
"""

import os
from pathlib import Path
from typing import Optional, List, Dict, Any
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# =============================================================================
# BASE PATHS
# =============================================================================

def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent.parent.parent.parent


def get_config_dir() -> Path:
    """Get the configuration directory."""
    config_dir = os.getenv("VISIONBOX_CONFIG_DIR")
    if config_dir:
        return Path(config_dir)
    return get_project_root() / "config"


def get_data_dir() -> Path:
    """Get the data directory."""
    data_dir = os.getenv("VISIONBOX_DATA_DIR")
    if data_dir:
        return Path(data_dir)
    return get_project_root() / "data"


# =============================================================================
# SETTINGS CLASSES
# =============================================================================

class DatabaseSettings(BaseSettings):
    """Database configuration."""
    model_config = SettingsConfigDict(env_prefix="DB_")
    
    url: str = Field(
        default="sqlite:///./visionbox.db",
        description="Database URL (SQLite for edge, PostgreSQL for cloud)"
    )
    echo: bool = Field(default=False, description="Enable SQL logging")
    pool_size: int = Field(default=10, description="Connection pool size")
    max_overflow: int = Field(default=20, description="Max overflow connections")


class RedisSettings(BaseSettings):
    """Redis configuration for caching and queues."""
    model_config = SettingsConfigDict(env_prefix="REDIS_")
    
    url: str = Field(default="redis://localhost:6379/0")
    max_connections: int = Field(default=10)
    decode_responses: bool = Field(default=True)


class InferenceSettings(BaseSettings):
    """Model inference configuration."""
    model_config = SettingsConfigDict(env_prefix="INFERENCE_")
    
    # Default device
    default_device: str = Field(default="cuda:0")
    
    # TensorRT settings
    tensorrt_workspace_mb: int = Field(default=4096)
    tensorrt_fp16: bool = Field(default=True)
    tensorrt_int8: bool = Field(default=False)
    
    # Batch settings
    max_batch_size: int = Field(default=8)
    dynamic_batching: bool = Field(default=True)
    batch_timeout_ms: int = Field(default=50)
    
    # Model paths
    models_dir: Path = Field(default_factory=lambda: get_data_dir() / "models")
    engines_dir: Path = Field(default_factory=lambda: get_data_dir() / "engines")


class CloudSettings(BaseSettings):
    """Cloud offload configuration."""
    model_config = SettingsConfigDict(env_prefix="CLOUD_")
    
    enabled: bool = Field(default=False)
    provider: str = Field(default="gcp", description="gcp, aws, or azure")
    region: str = Field(default="us-central1")
    
    # GCP specific
    gcp_project_id: Optional[str] = Field(default=None)
    gcp_credentials_path: Optional[str] = Field(default=None)
    
    # AWS specific
    aws_access_key_id: Optional[str] = Field(default=None)
    aws_secret_access_key: Optional[str] = Field(default=None)
    
    # Connection settings
    timeout_seconds: int = Field(default=30)
    max_retries: int = Field(default=3)
    max_concurrent_requests: int = Field(default=10)


class APISettings(BaseSettings):
    """API server configuration."""
    model_config = SettingsConfigDict(env_prefix="API_")
    
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    workers: int = Field(default=1)
    reload: bool = Field(default=False)
    
    # CORS
    cors_origins: List[str] = Field(default=["*"])
    cors_allow_credentials: bool = Field(default=True)
    
    # Security
    api_key_enabled: bool = Field(default=False)
    api_key: Optional[str] = Field(default=None)
    jwt_secret: Optional[str] = Field(default=None)
    jwt_algorithm: str = Field(default="HS256")
    
    # Rate limiting
    rate_limit_enabled: bool = Field(default=True)
    rate_limit_requests: int = Field(default=1000)
    rate_limit_window_seconds: int = Field(default=60)


class StorageSettings(BaseSettings):
    """Storage configuration for media files."""
    model_config = SettingsConfigDict(env_prefix="STORAGE_")
    
    type: str = Field(default="local", description="local, s3, or gcs")
    local_path: Path = Field(default_factory=lambda: get_data_dir() / "media")
    
    # S3/MinIO settings
    s3_bucket: Optional[str] = Field(default=None)
    s3_endpoint: Optional[str] = Field(default=None)
    s3_access_key: Optional[str] = Field(default=None)
    s3_secret_key: Optional[str] = Field(default=None)
    
    # Retention
    retention_days: int = Field(default=30)
    max_storage_gb: int = Field(default=100)


class LoggingSettings(BaseSettings):
    """Logging configuration."""
    model_config = SettingsConfigDict(env_prefix="LOG_")
    
    level: str = Field(default="INFO")
    format: str = Field(default="json", description="json or text")
    file_path: Optional[Path] = Field(default=None)
    max_file_size_mb: int = Field(default=100)
    backup_count: int = Field(default=5)


class Settings(BaseSettings):
    """Main application settings."""
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
    
    # Application
    app_name: str = Field(default="VisionBox")
    app_env: str = Field(default="development", description="development, staging, production")
    debug: bool = Field(default=False)
    
    # Deployment mode
    deployment_mode: str = Field(
        default="edge_first",
        description="edge_first, edge_only, cloud_first, hybrid"
    )
    
    # Industry
    industry: str = Field(default="retail", description="retail, manufacturing, surveillance")
    
    # Sub-settings
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    inference: InferenceSettings = Field(default_factory=InferenceSettings)
    cloud: CloudSettings = Field(default_factory=CloudSettings)
    api: APISettings = Field(default_factory=APISettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    
    @field_validator("app_env")
    @classmethod
    def validate_env(cls, v):
        allowed = ["development", "staging", "production"]
        if v not in allowed:
            raise ValueError(f"app_env must be one of {allowed}")
        return v
    
    @field_validator("deployment_mode")
    @classmethod
    def validate_deployment_mode(cls, v):
        allowed = ["edge_first", "edge_only", "cloud_first", "hybrid"]
        if v not in allowed:
            raise ValueError(f"deployment_mode must be one of {allowed}")
        return v


# =============================================================================
# SETTINGS SINGLETON
# =============================================================================

@lru_cache()
def get_settings() -> Settings:
    """
    Get application settings (cached).
    
    Usage:
        settings = get_settings()
        print(settings.database.url)
    """
    return Settings()


def reload_settings() -> Settings:
    """Force reload settings (clears cache)."""
    get_settings.cache_clear()
    return get_settings()
