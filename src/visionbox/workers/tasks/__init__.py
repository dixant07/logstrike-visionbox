"""
VisionBox Workers Tasks Package
"""

from . import model_tasks
from . import inference_tasks
from . import analytics_tasks

__all__ = [
    "model_tasks",
    "inference_tasks",
    "analytics_tasks",
]
