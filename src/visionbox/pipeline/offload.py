"""
VisionBox Cloud Offload Manager

Manages conditional offloading of inference tasks to cloud endpoints.
"""

import asyncio
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Any
from datetime import datetime
import structlog
import httpx

from .frame_source import Frame
from .stage import StageResult, Detection, Track

logger = structlog.get_logger(__name__)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class OffloadConfig:
    """Configuration for cloud offload."""
    enabled: bool = False
    provider: str = "gcp"
    endpoint: Optional[str] = None
    api_key: Optional[str] = None
    timeout_seconds: int = 30
    max_retries: int = 3
    
    # Trigger conditions
    gpu_util_threshold: float = 85.0
    queue_depth_threshold: int = 10
    latency_threshold_ms: float = 100.0


@dataclass
class OffloadMetrics:
    """Metrics for cloud offload decisions."""
    total_requests: int = 0
    offloaded_requests: int = 0
    failed_requests: int = 0
    avg_cloud_latency_ms: float = 0.0
    avg_edge_latency_ms: float = 0.0


# =============================================================================
# OFFLOAD MANAGER
# =============================================================================

class OffloadManager:
    """
    Manages cloud offload decisions and execution.
    
    Features:
    - Conditional offload based on triggers (GPU util, queue depth, latency)
    - Automatic fallback to edge on cloud failure
    - Metrics collection for offload decisions
    - Support for multiple cloud providers
    """
    
    def __init__(
        self,
        enabled: bool = False,
        provider: str = "gcp",
        endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        self.config = OffloadConfig(
            enabled=enabled,
            provider=provider,
            endpoint=endpoint,
            api_key=api_key,
        )
        
        self._metrics = OffloadMetrics()
        self._http_client: Optional[httpx.AsyncClient] = None
        self._stage_configs: Dict[str, Dict[str, Any]] = {}
        
        # Cloud provider endpoints
        self._endpoints = {
            "gcp": "https://vision-api.cloud.visionbox.io/v1",
            "aws": "https://vision-api.aws.visionbox.io/v1",  
            "azure": "https://vision-api.azure.visionbox.io/v1",
        }
        
        logger.debug(
            "OffloadManager created",
            enabled=enabled,
            provider=provider,
        )
    
    async def initialize(self):
        """Initialize the HTTP client."""
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                timeout=self.config.timeout_seconds,
                headers={
                    "X-API-Key": self.config.api_key or "",
                    "Content-Type": "application/json",
                }
            )
    
    async def cleanup(self):
        """Cleanup resources."""
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None
    
    def configure_stage(
        self,
        stage_name: str,
        trigger: Optional[str] = None,
        cloud_endpoint: Optional[str] = None,
        cloud_model: Optional[str] = None,
    ):
        """Configure offload for a specific stage."""
        self._stage_configs[stage_name] = {
            "trigger": trigger,
            "endpoint": cloud_endpoint,
            "model": cloud_model,
        }
    
    def should_offload(
        self,
        stage_name: str,
        metrics: Any,  # PipelineMetrics
    ) -> bool:
        """
        Determine if a stage should be offloaded to cloud.
        
        Checks:
        1. Is cloud offload enabled globally?
        2. Is offload configured for this stage?
        3. Does the trigger condition match?
        """
        if not self.config.enabled:
            return False
        
        stage_config = self._stage_configs.get(stage_name)
        if not stage_config:
            return False
        
        trigger = stage_config.get("trigger")
        if not trigger:
            return False
        
        # Evaluate trigger condition
        return self._evaluate_trigger(trigger, metrics)
    
    def _evaluate_trigger(self, trigger: str, metrics: Any) -> bool:
        """Evaluate a trigger condition."""
        try:
            # Parse common trigger patterns
            if "gpu_util" in trigger.lower():
                # e.g., "gpu_util > 85%"
                threshold = self._extract_threshold(trigger)
                current_gpu_util = self._get_gpu_utilization()
                return current_gpu_util > threshold
            
            elif "queue_depth" in trigger.lower():
                # e.g., "queue_depth > 10"
                threshold = self._extract_threshold(trigger)
                # TODO: Get actual queue depth
                return False
            
            elif "latency" in trigger.lower():
                # e.g., "latency > 100ms"
                threshold = self._extract_threshold(trigger)
                return metrics.avg_latency_ms > threshold
            
            elif trigger.lower() == "always":
                return True
            
            elif trigger.lower() == "never":
                return False
            
            # Default: try to eval as Python expression (UNSAFE - only for internal use)
            return False
            
        except Exception as e:
            logger.warning(f"Failed to evaluate trigger: {trigger}", error=str(e))
            return False
    
    def _extract_threshold(self, trigger: str) -> float:
        """Extract numeric threshold from trigger string."""
        import re
        match = re.search(r'[\d.]+', trigger)
        if match:
            return float(match.group())
        return 0.0
    
    def _get_gpu_utilization(self) -> float:
        """Get current GPU utilization."""
        # TODO: Use pynvml or nvidia-smi
        return 50.0  # Placeholder
    
    async def execute(
        self,
        stage_name: str,
        frame: Frame,
        previous_results: Dict[str, StageResult],
    ) -> StageResult:
        """Execute inference on cloud."""
        if self._http_client is None:
            await self.initialize()
        
        self._metrics.total_requests += 1
        start_time = time.time()
        
        try:
            # Prepare request
            endpoint = self._get_endpoint(stage_name)
            payload = self._prepare_payload(stage_name, frame, previous_results)
            
            # Make request
            response = await self._http_client.post(
                endpoint,
                json=payload,
            )
            response.raise_for_status()
            
            # Parse response
            result_data = response.json()
            result = self._parse_response(stage_name, result_data)
            result.latency_ms = (time.time() - start_time) * 1000
            result.executed_on = "cloud"
            
            # Update metrics
            self._metrics.offloaded_requests += 1
            self._update_avg_latency("cloud", result.latency_ms)
            
            logger.debug(
                "Cloud inference completed",
                stage=stage_name,
                latency_ms=result.latency_ms,
            )
            
            return result
            
        except Exception as e:
            self._metrics.failed_requests += 1
            logger.error(
                "Cloud inference failed",
                stage=stage_name,
                error=str(e),
            )
            
            return StageResult(
                stage_name=stage_name,
                success=False,
                error=f"Cloud inference failed: {str(e)}",
                latency_ms=(time.time() - start_time) * 1000,
                executed_on="cloud",
            )
    
    def _get_endpoint(self, stage_name: str) -> str:
        """Get the cloud endpoint for a stage."""
        stage_config = self._stage_configs.get(stage_name, {})
        
        if stage_config.get("endpoint"):
            return stage_config["endpoint"]
        
        # Default endpoint based on stage type
        base = self.config.endpoint or self._endpoints.get(self.config.provider, "")
        
        if "detection" in stage_name.lower():
            return f"{base}/detect"
        elif "tracking" in stage_name.lower():
            return f"{base}/track"
        elif "embedding" in stage_name.lower():
            return f"{base}/embed"
        elif "reasoning" in stage_name.lower() or "vlm" in stage_name.lower():
            return f"{base}/reason"
        else:
            return f"{base}/inference"
    
    def _prepare_payload(
        self,
        stage_name: str,
        frame: Frame,
        previous_results: Dict[str, StageResult],
    ) -> Dict[str, Any]:
        """Prepare the request payload."""
        import base64
        import cv2
        
        # Encode frame as base64 JPEG
        try:
            _, buffer = cv2.imencode('.jpg', frame.data, [cv2.IMWRITE_JPEG_QUALITY, 85])
            image_b64 = base64.b64encode(buffer).decode('utf-8')
        except Exception:
            image_b64 = ""
        
        payload = {
            "frame_id": frame.frame_id,
            "timestamp": frame.timestamp.isoformat(),
            "image": image_b64,
            "stage": stage_name,
        }
        
        # Add previous results if needed
        for prev_stage, prev_result in previous_results.items():
            if prev_result.detections:
                payload["detections"] = [
                    {
                        "bbox": d.bbox,
                        "class_name": d.class_name,
                        "confidence": d.confidence,
                    }
                    for d in prev_result.detections
                ]
            if prev_result.tracks:
                payload["tracks"] = [
                    {
                        "track_id": t.track_id,
                        "bbox": t.bbox,
                        "class_name": t.class_name,
                    }
                    for t in prev_result.tracks
                ]
        
        return payload
    
    def _parse_response(
        self,
        stage_name: str,
        data: Dict[str, Any],
    ) -> StageResult:
        """Parse cloud response into StageResult."""
        result = StageResult(
            stage_name=stage_name,
            success=True,
        )
        
        # Parse detections
        if "detections" in data:
            result.detections = [
                Detection(
                    bbox=d.get("bbox", [0, 0, 0, 0]),
                    class_name=d.get("class_name", ""),
                    class_id=d.get("class_id", 0),
                    confidence=d.get("confidence", 0.0),
                )
                for d in data["detections"]
            ]
        
        # Parse tracks
        if "tracks" in data:
            result.tracks = [
                Track(
                    track_id=t.get("track_id", ""),
                    class_name=t.get("class_name", ""),
                    bbox=t.get("bbox", [0, 0, 0, 0]),
                    confidence=t.get("confidence", 0.0),
                    age_frames=t.get("age_frames", 0),
                )
                for t in data["tracks"]
            ]
        
        # Parse embeddings
        if "embeddings" in data:
            result.embeddings = data["embeddings"]
        
        # Parse reasoning output
        if "response" in data or "text" in data:
            result.reasoning_output = data.get("response") or data.get("text")
        
        return result
    
    def _update_avg_latency(self, location: str, latency_ms: float):
        """Update average latency metrics."""
        if location == "cloud":
            n = self._metrics.offloaded_requests
            self._metrics.avg_cloud_latency_ms = (
                (self._metrics.avg_cloud_latency_ms * (n - 1) + latency_ms) / n
            )
        else:
            n = self._metrics.total_requests - self._metrics.offloaded_requests
            if n > 0:
                self._metrics.avg_edge_latency_ms = (
                    (self._metrics.avg_edge_latency_ms * (n - 1) + latency_ms) / n
                )
    
    @property
    def metrics(self) -> OffloadMetrics:
        """Get offload metrics."""
        return self._metrics
    
    @property
    def is_enabled(self) -> bool:
        """Check if offload is enabled."""
        return self.config.enabled
