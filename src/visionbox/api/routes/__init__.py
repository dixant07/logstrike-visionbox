"""
VisionBox API Routes Package
"""

from . import pipelines, cameras, inference, config, events, analytics, health

__all__ = [
    "pipelines",
    "cameras", 
    "inference",
    "config",
    "events",
    "analytics",
    "health",
]
