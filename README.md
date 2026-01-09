# VisionBox AI Platform

Enterprise-grade AI vision platform for edge-first deployment with optional cloud offload.

## Features

- **Cascaded Pipelines**: Object detection (RF-DETR), tracking (SAM2), clustering (SigLIP), vision reasoning (SmolVLM2)
- **Edge-First**: All models run on NVIDIA Jetson with TensorRT optimization
- **Cloud Optional**: Per-component cloud offload based on customer configuration
- **Industry Agnostic**: Configurable for retail, manufacturing, and surveillance
- **Real-Time Streaming**: WebSocket APIs for live frames, inference results, and events

## Quick Start

```bash
# Install dependencies
pip install -e .

# Run the API server
visionbox serve

# Or with uvicorn directly
uvicorn visionbox.api.main:app --host 0.0.0.0 --port 8000
```

## Project Structure

```
visionbox/
├── api/                    # FastAPI application
│   ├── main.py            # App entry point
│   ├── routes/            # API route handlers
│   └── schemas/           # Pydantic request/response models
├── core/                   # Core business logic
│   ├── pipeline/          # Pipeline orchestrator
│   ├── inference/         # Model inference wrappers
│   └── config/            # Configuration management
├── db/                     # Database models and sessions
├── services/               # Business services
├── workers/                # Background workers
└── plugins/                # Industry plugins
```

## Configuration

```yaml
# config/pipeline.yaml
name: retail-analytics
deployment_mode: edge_first

stages:
  - name: detection
    model: rf-detr
    deployment:
      primary: edge
      edge_config:
        engine: tensorrt
        precision: fp16
```

## Documentation

- [API Documentation](./api/README.md)
- [OpenAPI Spec](./api/openapi.yaml)
- [WebSocket API](./api/websocket-api.md)

## License

Proprietary
