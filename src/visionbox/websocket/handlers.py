"""
VisionBox WebSocket - Stream Handlers

WebSocket endpoint handlers for real-time data streaming.
"""

import asyncio
import base64
import json
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any
import structlog
from fastapi import WebSocket, WebSocketDisconnect

from .manager import connection_manager, StreamType, ConnectedClient

logger = structlog.get_logger(__name__)


# =============================================================================
# MESSAGE TYPES
# =============================================================================

# Client -> Server
MSG_SUBSCRIBE = "subscribe"
MSG_UNSUBSCRIBE = "unsubscribe"
MSG_PONG = "pong"
MSG_PAUSE = "pause"
MSG_RESUME = "resume"
MSG_CONFIGURE = "configure"

# Server -> Client
MSG_SUBSCRIBED = "subscribed"
MSG_UNSUBSCRIBED = "unsubscribed"
MSG_FRAME = "frame"
MSG_INFERENCE = "inference"
MSG_EVENT = "event"
MSG_PING = "ping"
MSG_ERROR = "error"
MSG_METRICS = "metrics"


# =============================================================================
# FRAME STREAM HANDLER
# =============================================================================

async def frame_stream_handler(websocket: WebSocket, pipeline_id: str):
    """
    Handle WebSocket connection for frame streaming.
    
    Message Format (Server -> Client):
    {
        "type": "frame",
        "pipeline_id": "...",
        "camera_id": "...",
        "frame_id": "...",
        "timestamp": "ISO8601",
        "image": "base64 encoded JPEG",
        "width": 1920,
        "height": 1080,
        "fps": 15.2
    }
    """
    client_id = str(uuid.uuid4())
    
    try:
        client = await connection_manager.connect(
            websocket, StreamType.FRAMES, client_id
        )
        
        # Send connection acknowledgment
        await websocket.send_json({
            "type": "connected",
            "client_id": client_id,
            "stream_type": "frames",
            "pipeline_id": pipeline_id,
        })
        
        # Default subscription to this pipeline
        connection_manager.subscribe(
            client_id, StreamType.FRAMES, f"pipeline:{pipeline_id}",
            filters={"pipeline_ids": [pipeline_id]},
        )
        
        # Handle messages
        while True:
            try:
                data = await websocket.receive_json()
                await _handle_client_message(client, data, StreamType.FRAMES)
            except WebSocketDisconnect:
                break
            except Exception as e:
                logger.error(f"Frame stream error: {e}")
                await websocket.send_json({
                    "type": MSG_ERROR,
                    "code": 1003,
                    "message": str(e),
                })
                
    except Exception as e:
        logger.error(f"Frame stream connection error: {e}")
    finally:
        connection_manager.disconnect(client_id, StreamType.FRAMES)


async def broadcast_frame(
    pipeline_id: str,
    camera_id: str,
    frame_id: str,
    image_data: bytes,
    width: int,
    height: int,
    fps: float = 0.0,
):
    """Broadcast a frame to subscribed clients."""
    message = {
        "type": MSG_FRAME,
        "pipeline_id": pipeline_id,
        "camera_id": camera_id,
        "frame_id": frame_id,
        "timestamp": datetime.utcnow().isoformat(),
        "image": base64.b64encode(image_data).decode("utf-8"),
        "width": width,
        "height": height,
        "fps": fps,
    }
    
    await connection_manager.broadcast_to_filtered(
        StreamType.FRAMES, message, "pipeline_ids", pipeline_id
    )


# =============================================================================
# INFERENCE STREAM HANDLER
# =============================================================================

async def inference_stream_handler(websocket: WebSocket, pipeline_id: str):
    """
    Handle WebSocket connection for inference results streaming.
    
    Message Format (Server -> Client):
    {
        "type": "inference",
        "pipeline_id": "...",
        "frame_id": "...",
        "timestamp": "ISO8601",
        "latency_ms": 45.2,
        "stages": [
            {
                "name": "detection",
                "latency_ms": 23.5,
                "detections": [...]
            },
            {
                "name": "tracking",
                "latency_ms": 21.7,
                "tracks": [...]
            }
        ]
    }
    """
    client_id = str(uuid.uuid4())
    
    try:
        client = await connection_manager.connect(
            websocket, StreamType.INFERENCE, client_id
        )
        
        await websocket.send_json({
            "type": "connected",
            "client_id": client_id,
            "stream_type": "inference",
            "pipeline_id": pipeline_id,
        })
        
        connection_manager.subscribe(
            client_id, StreamType.INFERENCE, f"pipeline:{pipeline_id}",
            filters={"pipeline_ids": [pipeline_id]},
        )
        
        while True:
            try:
                data = await websocket.receive_json()
                await _handle_client_message(client, data, StreamType.INFERENCE)
            except WebSocketDisconnect:
                break
            except Exception as e:
                logger.error(f"Inference stream error: {e}")
                await websocket.send_json({
                    "type": MSG_ERROR,
                    "code": 1003,
                    "message": str(e),
                })
                
    except Exception as e:
        logger.error(f"Inference stream connection error: {e}")
    finally:
        connection_manager.disconnect(client_id, StreamType.INFERENCE)


async def broadcast_inference_result(
    pipeline_id: str,
    frame_id: str,
    stages: List[Dict[str, Any]],
    total_latency_ms: float,
):
    """Broadcast inference results to subscribed clients."""
    message = {
        "type": MSG_INFERENCE,
        "pipeline_id": pipeline_id,
        "frame_id": frame_id,
        "timestamp": datetime.utcnow().isoformat(),
        "latency_ms": total_latency_ms,
        "stages": stages,
    }
    
    await connection_manager.broadcast_to_filtered(
        StreamType.INFERENCE, message, "pipeline_ids", pipeline_id
    )


# =============================================================================
# EVENTS STREAM HANDLER
# =============================================================================

async def events_stream_handler(websocket: WebSocket):
    """
    Handle WebSocket connection for events streaming.
    
    Message Format (Server -> Client):
    {
        "type": "event",
        "event_type": "intrusion_detected",
        "severity": "high",
        "camera_id": "...",
        "zone_id": "...",
        "timestamp": "ISO8601",
        "payload": {...},
        "thumbnail": "base64" (optional)
    }
    """
    client_id = str(uuid.uuid4())
    
    try:
        client = await connection_manager.connect(
            websocket, StreamType.EVENTS, client_id
        )
        
        await websocket.send_json({
            "type": "connected",
            "client_id": client_id,
            "stream_type": "events",
        })
        
        # Subscribe to all events by default
        connection_manager.subscribe(
            client_id, StreamType.EVENTS, "all_events",
            filters={},  # No filter = all events
        )
        
        while True:
            try:
                data = await websocket.receive_json()
                await _handle_client_message(client, data, StreamType.EVENTS)
            except WebSocketDisconnect:
                break
            except Exception as e:
                logger.error(f"Events stream error: {e}")
                await websocket.send_json({
                    "type": MSG_ERROR,
                    "code": 1003,
                    "message": str(e),
                })
                
    except Exception as e:
        logger.error(f"Events stream connection error: {e}")
    finally:
        connection_manager.disconnect(client_id, StreamType.EVENTS)


async def broadcast_event(
    event_type: str,
    severity: str,
    camera_id: Optional[str] = None,
    zone_id: Optional[str] = None,
    payload: Optional[Dict[str, Any]] = None,
    thumbnail: Optional[bytes] = None,
):
    """Broadcast an event to subscribed clients."""
    message = {
        "type": MSG_EVENT,
        "event_type": event_type,
        "severity": severity,
        "camera_id": camera_id,
        "zone_id": zone_id,
        "timestamp": datetime.utcnow().isoformat(),
        "payload": payload or {},
    }
    
    if thumbnail:
        message["thumbnail"] = base64.b64encode(thumbnail).decode("utf-8")
    
    # Broadcast to all event subscribers
    await connection_manager.broadcast(StreamType.EVENTS, message)


# =============================================================================
# METRICS STREAM HANDLER
# =============================================================================

async def metrics_stream_handler(websocket: WebSocket):
    """
    Handle WebSocket connection for metrics streaming.
    
    Message Format (Server -> Client):
    {
        "type": "metrics",
        "timestamp": "ISO8601",
        "system": {
            "cpu_percent": 45.2,
            "memory_percent": 62.1,
            "gpu_utilization": 78.5,
            "gpu_memory_used_mb": 24576
        },
        "pipelines": [
            {
                "pipeline_id": "...",
                "status": "running",
                "fps": 14.8,
                "latency_ms": 67.2,
                "frames_processed": 12456
            }
        ]
    }
    """
    client_id = str(uuid.uuid4())
    
    try:
        client = await connection_manager.connect(
            websocket, StreamType.METRICS, client_id
        )
        
        await websocket.send_json({
            "type": "connected",
            "client_id": client_id,
            "stream_type": "metrics",
        })
        
        # Metrics stream with interval
        interval = 5  # seconds
        
        while True:
            try:
                # Check for client messages (non-blocking)
                try:
                    data = await asyncio.wait_for(
                        websocket.receive_json(),
                        timeout=interval,
                    )
                    
                    if data.get("type") == MSG_CONFIGURE:
                        interval = data.get("interval", 5)
                        interval = max(1, min(60, interval))  # Clamp to 1-60s
                        
                    elif data.get("type") == MSG_PONG:
                        connection_manager.handle_pong(client_id)
                        
                    else:
                        await _handle_client_message(client, data, StreamType.METRICS)
                        
                except asyncio.TimeoutError:
                    # No message, send metrics
                    pass
                
                # Send metrics update
                if not client.is_paused:
                    metrics = await _collect_metrics()
                    await websocket.send_json(metrics)
                    
            except WebSocketDisconnect:
                break
            except Exception as e:
                logger.error(f"Metrics stream error: {e}")
                try:
                    await websocket.send_json({
                        "type": MSG_ERROR,
                        "code": 1003,
                        "message": str(e),
                    })
                except:
                    break
                
    except Exception as e:
        logger.error(f"Metrics stream connection error: {e}")
    finally:
        connection_manager.disconnect(client_id, StreamType.METRICS)


async def _collect_metrics() -> Dict[str, Any]:
    """Collect current system and pipeline metrics."""
    # System metrics
    system_metrics = {
        "cpu_percent": 0.0,
        "memory_percent": 0.0,
        "gpu_utilization": 0.0,
        "gpu_memory_used_mb": 0,
    }
    
    try:
        import psutil
        system_metrics["cpu_percent"] = psutil.cpu_percent()
        system_metrics["memory_percent"] = psutil.virtual_memory().percent
    except ImportError:
        pass
    
    # GPU metrics (mock for now)
    # TODO: Use pynvml for actual GPU metrics
    system_metrics["gpu_utilization"] = 65.0
    system_metrics["gpu_memory_used_mb"] = 24576
    
    # Pipeline metrics
    pipeline_metrics = []
    
    # TODO: Get actual pipeline metrics from PipelineManager
    # For now, return mock data
    pipeline_metrics.append({
        "pipeline_id": "default",
        "status": "running",
        "fps": 14.8,
        "latency_ms": 67.2,
        "frames_processed": 12456,
    })
    
    return {
        "type": MSG_METRICS,
        "timestamp": datetime.utcnow().isoformat(),
        "system": system_metrics,
        "pipelines": pipeline_metrics,
    }


# =============================================================================
# MESSAGE HANDLERS
# =============================================================================

async def _handle_client_message(
    client: ConnectedClient,
    data: Dict[str, Any],
    stream_type: StreamType,
):
    """Handle incoming client message."""
    msg_type = data.get("type")
    
    if msg_type == MSG_SUBSCRIBE:
        # Handle subscription request
        filters = data.get("filters", {})
        options = data.get("options", {})
        sub_id = data.get("subscription_id", str(uuid.uuid4()))
        
        connection_manager.subscribe(
            client.client_id, stream_type, sub_id,
            filters=filters, options=options,
        )
        
        await client.websocket.send_json({
            "type": MSG_SUBSCRIBED,
            "subscription_id": sub_id,
        })
        
    elif msg_type == MSG_UNSUBSCRIBE:
        sub_id = data.get("subscription_id")
        if sub_id:
            connection_manager.unsubscribe(client.client_id, sub_id)
            await client.websocket.send_json({
                "type": MSG_UNSUBSCRIBED,
                "subscription_id": sub_id,
            })
            
    elif msg_type == MSG_PONG:
        connection_manager.handle_pong(client.client_id)
        
    elif msg_type == MSG_PAUSE:
        connection_manager.pause_client(client.client_id)
        
    elif msg_type == MSG_RESUME:
        connection_manager.resume_client(client.client_id)
        
    else:
        logger.warning(f"Unknown message type: {msg_type}")
