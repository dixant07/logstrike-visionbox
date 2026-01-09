"""
VisionBox Tests - Conftest

Shared fixtures for all tests.
"""

import pytest
import asyncio
from pathlib import Path
from typing import Generator, AsyncGenerator
import tempfile
import shutil

# =============================================================================
# ASYNC FIXTURES
# =============================================================================

@pytest.fixture(scope="session")
def event_loop():
    """Create event loop for async tests."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


# =============================================================================
# TEMP DIRECTORIES
# =============================================================================

@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for tests."""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def models_dir(temp_dir: Path) -> Path:
    """Create a temporary models directory."""
    models = temp_dir / "models"
    models.mkdir()
    return models


@pytest.fixture
def engines_dir(temp_dir: Path) -> Path:
    """Create a temporary engines directory."""
    engines = temp_dir / "engines"
    engines.mkdir()
    return engines


# =============================================================================
# DATABASE FIXTURES
# =============================================================================

@pytest.fixture
def test_db(temp_dir: Path):
    """Create a test database."""
    import os
    
    db_path = temp_dir / "test.db"
    os.environ["DATABASE_URL"] = f"sqlite:///{db_path}"
    
    from visionbox.db.session import init_database
    init_database(seed_data=True)
    
    yield db_path
    
    # Cleanup
    if db_path.exists():
        db_path.unlink()


# =============================================================================
# API FIXTURES
# =============================================================================

@pytest.fixture
def test_client(test_db):
    """Create a test client for API tests."""
    from fastapi.testclient import TestClient
    from visionbox.api.main import app
    
    with TestClient(app) as client:
        yield client


@pytest.fixture
async def async_test_client(test_db):
    """Create an async test client for API tests."""
    from httpx import AsyncClient, ASGITransport
    from visionbox.api.main import app
    
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


# =============================================================================
# AUTH FIXTURES
# =============================================================================

@pytest.fixture
def mock_user():
    """Create a mock authenticated user."""
    from visionbox.auth.models import User, UserRole
    
    return User(
        uid="test-user-123",
        email="test@example.com",
        display_name="Test User",
        roles=[UserRole.ADMIN],
    )


@pytest.fixture
def mock_api_key():
    """Create a mock API key."""
    from visionbox.auth.middleware import generate_api_key
    from visionbox.auth.models import UserRole
    
    raw_key, api_key = generate_api_key(
        name="Test API Key",
        user_id="test-user-123",
        roles=[UserRole.API_USER],
        scopes=["*"],
    )
    
    return raw_key, api_key


@pytest.fixture
def auth_headers(mock_api_key):
    """Get auth headers with API key."""
    raw_key, _ = mock_api_key
    return {"X-API-Key": raw_key}


# =============================================================================
# INFERENCE FIXTURES
# =============================================================================

@pytest.fixture
def sample_image():
    """Create a sample test image."""
    import numpy as np
    
    # Create a simple 640x640 RGB image
    image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    return image


@pytest.fixture
def sample_image_path(temp_dir: Path, sample_image) -> Path:
    """Save sample image to file."""
    import cv2
    
    path = temp_dir / "test_image.jpg"
    cv2.imwrite(str(path), sample_image)
    return path


# =============================================================================
# PIPELINE FIXTURES
# =============================================================================

@pytest.fixture
def sample_pipeline_config():
    """Create a sample pipeline configuration."""
    return {
        "name": "test-pipeline",
        "description": "Test pipeline",
        "input_config": {
            "type": "test",
            "uri": "test://source",
            "fps": 15,
        },
        "stages": [
            {
                "name": "detection",
                "model_id": "rf-detr",
                "edge_engine": "tensorrt",
                "edge_precision": "fp16",
            }
        ],
    }


# =============================================================================
# MODEL FIXTURES
# =============================================================================

@pytest.fixture
def mock_model_registry(models_dir: Path):
    """Create a mock model registry."""
    from visionbox.model_hub import model_registry
    
    model_registry.set_cache_dir(models_dir)
    return model_registry
