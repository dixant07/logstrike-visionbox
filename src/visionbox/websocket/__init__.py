"""
VisionBox WebSocket Package

Real-time streaming endpoints for frames, inference, events, and metrics.
"""

from .handlers import (
    frame_stream_handler,
    inference_stream_handler,
    events_stream_handler,
    metrics_stream_handler,
)
from .manager import ConnectionManager, connection_manager

__all__ = [
    "frame_stream_handler",
    "inference_stream_handler", 
    "events_stream_handler",
    "metrics_stream_handler",
    "ConnectionManager",
    "connection_manager",
]
