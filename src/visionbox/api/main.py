"""
VisionBox API - FastAPI Application

Main entry point for the REST and WebSocket APIs.
"""

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import structlog

from visionbox import __version__
from visionbox.core import get_settings
from visionbox.db.session import init_database

# Import routers
from .routes import (
    pipelines,
    cameras,
    inference,
    config,
    events,
    analytics,
    health,
    models,
    auth,
    tasks,
)


# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.JSONRenderer()
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
)

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    """Application lifespan handler."""
    settings = get_settings()
    
    # Startup
    logger.info(
        "Starting VisionBox API",
        version=__version__,
        env=settings.app_env,
        deployment_mode=settings.deployment_mode,
    )
    
    # Initialize database
    init_database(seed_data=True)
    logger.info("Database initialized")
    
    # TODO: Initialize model engines
    # TODO: Start background workers
    
    yield
    
    # Shutdown
    logger.info("Shutting down VisionBox API")
    # TODO: Cleanup resources


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    
    app = FastAPI(
        title="VisionBox AI Platform",
        description="Enterprise-grade AI vision platform for edge-first deployment",
        version=__version__,
        docs_url="/api/docs" if settings.debug else None,
        redoc_url="/api/redoc" if settings.debug else None,
        openapi_url="/api/openapi.json" if settings.debug else None,
        lifespan=lifespan,
    )
    
    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_credentials=settings.api.cors_allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Exception handlers
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error("Unhandled exception", error=str(exc), path=request.url.path)
        return JSONResponse(
            status_code=500,
            content={"code": "INTERNAL_ERROR", "message": "An unexpected error occurred"},
        )
    
    # Register routers
    app.include_router(health.router, prefix="/api/v1", tags=["Health"])
    app.include_router(pipelines.router, prefix="/api/v1/pipelines", tags=["Pipelines"])
    app.include_router(cameras.router, prefix="/api/v1/cameras", tags=["Cameras"])
    app.include_router(inference.router, prefix="/api/v1/inference", tags=["Inference"])
    app.include_router(config.router, prefix="/api/v1/config", tags=["Configuration"])
    app.include_router(events.router, prefix="/api/v1/events", tags=["Events"])
    app.include_router(analytics.router, prefix="/api/v1/analytics", tags=["Analytics"])
    app.include_router(models.router, prefix="/api/v1/models", tags=["Models"])
    app.include_router(auth.router, prefix="/api/v1/auth", tags=["Authentication"])
    app.include_router(tasks.router, prefix="/api/v1/tasks", tags=["Tasks"])
    
    # Root endpoint
    @app.get("/")
    async def root():
        return {
            "name": "VisionBox AI Platform",
            "version": __version__,
            "docs": "/api/docs",
        }
    
    # ==========================================================================
    # WebSocket Endpoints
    # ==========================================================================
    from fastapi import WebSocket
    from visionbox.websocket import (
        frame_stream_handler,
        inference_stream_handler,
        events_stream_handler,
        metrics_stream_handler,
    )
    
    @app.websocket("/ws/frames/{pipeline_id}")
    async def websocket_frames(websocket: WebSocket, pipeline_id: str):
        """Stream video frames from a pipeline."""
        await frame_stream_handler(websocket, pipeline_id)
    
    @app.websocket("/ws/inference/{pipeline_id}")
    async def websocket_inference(websocket: WebSocket, pipeline_id: str):
        """Stream inference results from a pipeline."""
        await inference_stream_handler(websocket, pipeline_id)
    
    @app.websocket("/ws/events")
    async def websocket_events(websocket: WebSocket):
        """Stream events and alerts."""
        await events_stream_handler(websocket)
    
    @app.websocket("/ws/metrics")
    async def websocket_metrics(websocket: WebSocket):
        """Stream system and pipeline metrics."""
        await metrics_stream_handler(websocket)
    
    return app


# Create the app instance
app = create_app()
