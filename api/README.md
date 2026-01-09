# VisionBox AI Platform - API Documentation

Enterprise-grade AI vision platform API for edge-first deployment with optional cloud offload.

## Quick Start

### Base URL
```
# Edge device (Jetson)
http://localhost:8000/api/v1

# Cloud (optional)
https://{region}.visionbox.io/api/v1
```

### Authentication
```bash
# API Key
curl -H "X-API-Key: your-api-key" http://localhost:8000/api/v1/health

# JWT Bearer Token
curl -H "Authorization: Bearer your-jwt-token" http://localhost:8000/api/v1/health
```

---

## API Overview

| Category | Endpoints | Description |
|----------|-----------|-------------|
| **Pipelines** | `/pipelines/*` | Pipeline lifecycle, metrics, offload control |
| **Cameras** | `/cameras/*` | Camera registration, calibration, zones |
| **Inference** | `/inference/*` | Detection, tracking, embedding, reasoning |
| **Configuration** | `/config/*` | Models, cloud, industry settings |
| **Events** | `/events/*`, `/alerts/*` | Event queries, alert rules, SSE stream |
| **Analytics** | `/analytics/*` | Counts, dwell-time, heatmaps, trajectories |
| **Health** | `/health/*` | System health, GPU status, model status |

---

## Core Workflows

### 1. Create and Start a Pipeline

```bash
# Create pipeline
curl -X POST http://localhost:8000/api/v1/pipelines \
  -H "Content-Type: application/json" \
  -d '{
    "name": "retail-store-1",
    "deployment_mode": "edge_first",
    "input": {
      "type": "rtsp",
      "uri": "rtsp://camera1.local/stream",
      "fps": 15
    },
    "stages": [
      {"name": "detection", "model": "rf-detr"},
      {"name": "tracking", "model": "sam2", "depends_on": ["detection"]}
    ]
  }'

# Start pipeline
curl -X POST http://localhost:8000/api/v1/pipelines/retail-store-1/start
```

### 2. Run Single-Image Inference

```bash
# Object detection
curl -X POST http://localhost:8000/api/v1/inference/detect \
  -F "image=@frame.jpg" \
  -F "confidence_threshold=0.5"

# Vision reasoning (OCR)
curl -X POST http://localhost:8000/api/v1/inference/reason \
  -F "image=@product.jpg" \
  -F "prompt=What is the price on this tag?" \
  -F "task=ocr"
```

### 3. Toggle Cloud Offload

```bash
# Enable cloud offload for vision reasoning stage
curl -X POST http://localhost:8000/api/v1/pipelines/retail-store-1/stages/vision_reasoning/offload \
  -H "Content-Type: application/json" \
  -d '{"enabled": true, "trigger": "gpu_util > 85%"}'
```

### 4. Subscribe to Real-Time Events

```javascript
// WebSocket connection
const ws = new WebSocket('ws://localhost:8000/api/v1/ws/events?token=YOUR_TOKEN');

ws.onopen = () => {
  ws.send(JSON.stringify({
    type: 'subscribe',
    filters: {
      event_types: ['queue_alert', 'zone_violation'],
      severity: ['warning', 'critical']
    }
  }));
};

ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  console.log('Event:', data);
};
```

---

## Files

| File | Description |
|------|-------------|
| [openapi.yaml](./openapi.yaml) | OpenAPI 3.1 specification (REST API) |
| [websocket-api.md](./websocket-api.md) | WebSocket API specification |

---

## Response Formats

### Success Response
```json
{
  "id": "pipeline-123",
  "name": "retail-store-1",
  "status": "running",
  "created_at": "2025-01-09T18:00:00Z"
}
```

### Error Response
```json
{
  "code": "VALIDATION_ERROR",
  "message": "Invalid pipeline configuration",
  "errors": [
    {"field": "stages[0].model", "message": "Unknown model: invalid-model"}
  ]
}
```

### Paginated Response
```json
{
  "items": [...],
  "next_page_token": "abc123",
  "total_count": 150
}
```

---

## Rate Limits

| Endpoint Type | Limit |
|---------------|-------|
| REST API | 1000 req/min |
| Inference | 100 req/min |
| WebSocket Frames | 30 FPS/client |
| WebSocket Events | Unlimited |

---

## SDK Support (Planned)

- Python SDK
- JavaScript/TypeScript SDK
- Go SDK
