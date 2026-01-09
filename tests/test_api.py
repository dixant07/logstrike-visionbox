"""
VisionBox Tests - API Endpoint Tests

Tests for REST API endpoints.
"""

import pytest
from fastapi import status


# =============================================================================
# HEALTH ENDPOINT TESTS
# =============================================================================

@pytest.mark.api
class TestHealthEndpoints:
    """Tests for health check endpoints."""
    
    def test_health_check(self, test_client):
        """Test basic health check."""
        response = test_client.get("/api/v1/health")
        assert response.status_code == status.HTTP_200_OK
        
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
    
    def test_ready_check(self, test_client):
        """Test readiness check."""
        response = test_client.get("/api/v1/ready")
        assert response.status_code == status.HTTP_200_OK
        
        data = response.json()
        assert data["status"] in ["ready", "not_ready"]


# =============================================================================
# PIPELINE ENDPOINT TESTS
# =============================================================================

@pytest.mark.api
class TestPipelineEndpoints:
    """Tests for pipeline management endpoints."""
    
    def test_list_pipelines(self, test_client):
        """Test listing pipelines."""
        response = test_client.get("/api/v1/pipelines")
        assert response.status_code == status.HTTP_200_OK
        
        data = response.json()
        assert "items" in data
        assert "total" in data
    
    def test_get_pipeline_not_found(self, test_client):
        """Test getting non-existent pipeline."""
        response = test_client.get("/api/v1/pipelines/nonexistent-id")
        assert response.status_code == status.HTTP_404_NOT_FOUND
    
    def test_create_pipeline(self, test_client, sample_pipeline_config):
        """Test creating a pipeline."""
        response = test_client.post(
            "/api/v1/pipelines",
            json=sample_pipeline_config,
        )
        
        # Should succeed or return validation error
        assert response.status_code in [
            status.HTTP_201_CREATED,
            status.HTTP_200_OK,
            status.HTTP_422_UNPROCESSABLE_ENTITY,
        ]


# =============================================================================
# MODEL ENDPOINT TESTS
# =============================================================================

@pytest.mark.api
class TestModelEndpoints:
    """Tests for model management endpoints."""
    
    def test_list_models(self, test_client):
        """Test listing available models."""
        response = test_client.get("/api/v1/models")
        assert response.status_code == status.HTTP_200_OK
        
        data = response.json()
        assert "items" in data
        assert "total" in data
        assert data["total"] >= 5  # We have 5 predefined models
    
    def test_get_model_info(self, test_client):
        """Test getting model info."""
        response = test_client.get("/api/v1/models/rf-detr")
        assert response.status_code == status.HTTP_200_OK
        
        data = response.json()
        assert data["model_id"] == "rf-detr"
        assert data["name"] == "RF-DETR"
        assert data["model_type"] == "detection"
    
    def test_get_model_not_found(self, test_client):
        """Test getting non-existent model."""
        response = test_client.get("/api/v1/models/nonexistent")
        assert response.status_code == status.HTTP_404_NOT_FOUND
    
    def test_list_models_by_type(self, test_client):
        """Test filtering models by type."""
        response = test_client.get("/api/v1/models?model_type=detection")
        assert response.status_code == status.HTTP_200_OK
        
        data = response.json()
        for item in data["items"]:
            assert item["model_type"] == "detection"


# =============================================================================
# AUTH ENDPOINT TESTS
# =============================================================================

@pytest.mark.api
@pytest.mark.auth
class TestAuthEndpoints:
    """Tests for authentication endpoints."""
    
    def test_verify_token_unauthorized(self, test_client):
        """Test token verification without auth."""
        response = test_client.get("/api/v1/auth/verify")
        assert response.status_code == status.HTTP_401_UNAUTHORIZED
    
    def test_verify_token_with_api_key(self, test_client, auth_headers):
        """Test token verification with API key."""
        response = test_client.get(
            "/api/v1/auth/verify",
            headers=auth_headers,
        )
        assert response.status_code == status.HTTP_200_OK
        
        data = response.json()
        assert "uid" in data
    
    def test_get_current_user(self, test_client, auth_headers):
        """Test getting current user info."""
        response = test_client.get(
            "/api/v1/auth/me",
            headers=auth_headers,
        )
        assert response.status_code == status.HTTP_200_OK
        
        data = response.json()
        assert "uid" in data
        assert "roles" in data
    
    def test_list_api_keys(self, test_client, auth_headers):
        """Test listing user's API keys."""
        response = test_client.get(
            "/api/v1/auth/api-keys",
            headers=auth_headers,
        )
        assert response.status_code == status.HTTP_200_OK
        
        data = response.json()
        assert isinstance(data, list)
    
    def test_create_api_key(self, test_client, auth_headers):
        """Test creating an API key."""
        response = test_client.post(
            "/api/v1/auth/api-keys",
            headers=auth_headers,
            json={"name": "Test Key"},
        )
        assert response.status_code == status.HTTP_200_OK
        
        data = response.json()
        assert "key" in data
        assert "key_id" in data
        assert data["name"] == "Test Key"


# =============================================================================
# TASK ENDPOINT TESTS
# =============================================================================

@pytest.mark.api
class TestTaskEndpoints:
    """Tests for task management endpoints."""
    
    def test_get_task_status_not_found(self, test_client):
        """Test getting non-existent task status."""
        response = test_client.get("/api/v1/tasks/nonexistent-task-id")
        
        # Should return pending status for unknown tasks
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["status"] == "pending"
