# VisionBox WebSocket API Specification

This document defines the WebSocket endpoints for real-time streaming of video frames, 
inference results, and events.

## Connection Endpoints

### 1. Frame Stream WebSocket
```
ws://localhost:8000/api/v1/ws/frames/{camera_id}
wss://{cloud-region}.visionbox.io/api/v1/ws/frames/{camera_id}
```

#### Authentication
Include token in query parameter or header:
```
ws://localhost:8000/api/v1/ws/frames/cam-01?token=<JWT>
```

#### Client → Server Messages

```json
// Subscribe to frame stream
{
  "type": "subscribe",
  "options": {
    "fps": 5,                    // Desired FPS (server may throttle)
    "resolution": [640, 480],    // Optional downscale
    "format": "jpeg",            // jpeg | webp | raw
    "quality": 80,               // 1-100 for jpeg/webp
    "include_detections": true,  // Overlay detection boxes
    "include_tracks": true       // Overlay track IDs
  }
}

// Pause stream
{
  "type": "pause"
}

// Resume stream
{
  "type": "resume"
}

// Change options
{
  "type": "update_options",
  "options": {
    "fps": 10
  }
}
```

#### Server → Client Messages

```json
// Frame data
{
  "type": "frame",
  "camera_id": "cam-01",
  "frame_id": "f-12345",
  "timestamp": "2025-01-09T18:00:00.123Z",
  "data": "<base64-encoded-image>",
  "detections": [
    {
      "bbox": [0.1, 0.2, 0.3, 0.4],
      "class_name": "person",
      "confidence": 0.95,
      "track_id": "t-001"
    }
  ]
}

// Stream status
{
  "type": "status",
  "status": "streaming" | "paused" | "reconnecting" | "error",
  "message": "Optional status message"
}

// Error
{
  "type": "error",
  "code": "CAMERA_OFFLINE",
  "message": "Camera cam-01 is not available"
}
```

---

### 2. Inference Results WebSocket
```
ws://localhost:8000/api/v1/ws/inference/{pipeline_id}
```

Real-time stream of inference results from a running pipeline.

#### Client → Server Messages

```json
// Subscribe to inference results
{
  "type": "subscribe",
  "filters": {
    "stages": ["object_detection", "object_tracking"],  // Optional filter
    "classes": ["person", "vehicle"],                    // Optional class filter
    "zones": ["zone-entrance"],                          // Optional zone filter
    "min_confidence": 0.7
  }
}

// Unsubscribe
{
  "type": "unsubscribe"
}
```

#### Server → Client Messages

```json
// Detection result
{
  "type": "detection",
  "pipeline_id": "retail-analytics",
  "camera_id": "cam-01",
  "frame_id": "f-12345",
  "timestamp": "2025-01-09T18:00:00.123Z",
  "stage": "object_detection",
  "detections": [
    {
      "bbox": [0.1, 0.2, 0.3, 0.4],
      "class_name": "person",
      "confidence": 0.95
    }
  ],
  "latency_ms": 23.5
}

// Tracking result
{
  "type": "tracking",
  "pipeline_id": "retail-analytics",
  "camera_id": "cam-01",
  "frame_id": "f-12345",
  "timestamp": "2025-01-09T18:00:00.123Z",
  "stage": "object_tracking",
  "tracks": [
    {
      "track_id": "t-001",
      "class_name": "person",
      "bbox": [0.1, 0.2, 0.3, 0.4],
      "age_frames": 45,
      "velocity": [0.01, 0.02]
    }
  ],
  "new_tracks": ["t-002"],
  "lost_tracks": []
}

// Vision reasoning result
{
  "type": "reasoning",
  "pipeline_id": "retail-analytics",
  "camera_id": "cam-01",
  "frame_id": "f-12345",
  "timestamp": "2025-01-09T18:00:00.123Z",
  "stage": "vision_reasoning",
  "task": "ocr",
  "response": "Price tag shows $19.99",
  "executed_on": "edge",
  "latency_ms": 156.2
}

// Zone event
{
  "type": "zone_event",
  "pipeline_id": "retail-analytics",
  "camera_id": "cam-01",
  "timestamp": "2025-01-09T18:00:00.123Z",
  "event": "enter" | "exit" | "dwell",
  "zone_id": "zone-entrance",
  "track_id": "t-001",
  "dwell_seconds": 45.2  // For dwell events
}
```

---

### 3. Events WebSocket
```
ws://localhost:8000/api/v1/ws/events
```

Real-time stream of system events and alerts.

#### Client → Server Messages

```json
// Subscribe to events
{
  "type": "subscribe",
  "filters": {
    "event_types": ["zone_violation", "queue_alert", "detection"],
    "severity": ["warning", "critical"],
    "cameras": ["cam-01", "cam-02"],
    "zones": ["zone-checkout"]
  }
}

// Acknowledge event (for alerts)
{
  "type": "ack",
  "event_id": "evt-12345"
}
```

#### Server → Client Messages

```json
// Event notification
{
  "type": "event",
  "event": {
    "id": "evt-12345",
    "type": "queue_alert",
    "severity": "warning",
    "timestamp": "2025-01-09T18:00:00.123Z",
    "camera_id": "cam-01",
    "zone_id": "zone-checkout",
    "payload": {
      "queue_length": 8,
      "threshold": 5,
      "wait_time_avg_seconds": 120
    },
    "thumbnail_url": "/api/v1/events/evt-12345/media"
  }
}

// Alert acknowledgment confirmation
{
  "type": "ack_confirmed",
  "event_id": "evt-12345",
  "acked_by": "user@example.com",
  "acked_at": "2025-01-09T18:01:00.000Z"
}
```

---

### 4. Metrics WebSocket
```
ws://localhost:8000/api/v1/ws/metrics
```

Real-time system and pipeline metrics for dashboards.

#### Client → Server Messages

```json
// Subscribe to metrics
{
  "type": "subscribe",
  "metrics": ["gpu", "pipelines", "cameras"],
  "interval_seconds": 5
}
```

#### Server → Client Messages

```json
// GPU metrics
{
  "type": "gpu_metrics",
  "timestamp": "2025-01-09T18:00:00.000Z",
  "devices": [
    {
      "id": 0,
      "utilization_percent": 65.2,
      "memory_used_mb": 12456,
      "memory_total_mb": 65536,
      "temperature_c": 52,
      "power_watts": 85.3
    }
  ]
}

// Pipeline metrics
{
  "type": "pipeline_metrics",
  "timestamp": "2025-01-09T18:00:00.000Z",
  "pipelines": [
    {
      "id": "retail-analytics",
      "status": "running",
      "fps": 14.8,
      "latency_p50_ms": 45.2,
      "latency_p99_ms": 89.5,
      "frames_processed": 12456,
      "errors_last_minute": 0
    }
  ]
}

// Camera metrics
{
  "type": "camera_metrics",
  "timestamp": "2025-01-09T18:00:00.000Z",
  "cameras": [
    {
      "id": "cam-01",
      "status": "online",
      "fps": 15.0,
      "dropped_frames": 0,
      "last_frame_at": "2025-01-09T18:00:00.000Z"
    }
  ]
}
```

---

## Connection Management

### Heartbeat
Server sends ping every 30 seconds. Client must respond with pong within 10 seconds.
```json
// Server → Client
{"type": "ping", "timestamp": "2025-01-09T18:00:00.000Z"}

// Client → Server
{"type": "pong"}
```

### Reconnection
- Client should implement exponential backoff (1s, 2s, 4s, 8s, max 30s)
- On reconnect, client should resubscribe to previous subscriptions
- Server maintains subscription state for 60 seconds after disconnect

### Rate Limiting
- Frame streams: Max 30 FPS per client
- Inference results: Max 1000 messages/second per client
- Events: No limit (events are already rate-limited)

---

## Error Codes

| Code | Description |
|------|-------------|
| `AUTH_REQUIRED` | Missing or invalid authentication |
| `AUTH_EXPIRED` | Token expired, re-authenticate |
| `INVALID_MESSAGE` | Malformed message format |
| `RESOURCE_NOT_FOUND` | Camera/Pipeline not found |
| `CAMERA_OFFLINE` | Camera is not available |
| `PIPELINE_NOT_RUNNING` | Pipeline is not active |
| `RATE_LIMITED` | Too many requests |
| `INTERNAL_ERROR` | Server error |
