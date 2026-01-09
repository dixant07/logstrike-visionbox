"""
VisionBox Tests - Auth Tests

Tests for authentication and authorization.
"""

import pytest
from datetime import datetime, timedelta


# =============================================================================
# USER MODEL TESTS
# =============================================================================

@pytest.mark.auth
@pytest.mark.unit
class TestUserModel:
    """Tests for the User model."""
    
    def test_user_creation(self):
        """Test creating a user."""
        from visionbox.auth.models import User, UserRole
        
        user = User(
            uid="user-123",
            email="test@example.com",
            display_name="Test User",
            roles=[UserRole.VIEWER],
        )
        
        assert user.uid == "user-123"
        assert user.email == "test@example.com"
        assert UserRole.VIEWER in user.roles
    
    def test_user_has_role(self):
        """Test role checking."""
        from visionbox.auth.models import User, UserRole
        
        user = User(
            uid="user-123",
            roles=[UserRole.OPERATOR],
        )
        
        assert user.has_role(UserRole.OPERATOR)
        assert not user.has_role(UserRole.ADMIN)
    
    def test_admin_has_all_roles(self):
        """Test that admin has access to all roles."""
        from visionbox.auth.models import User, UserRole
        
        admin = User(
            uid="admin-123",
            roles=[UserRole.ADMIN],
        )
        
        # Admin should have access to all roles
        assert admin.has_role(UserRole.VIEWER)
        assert admin.has_role(UserRole.OPERATOR)
        assert admin.has_role(UserRole.ADMIN)
        assert admin.is_admin


# =============================================================================
# API KEY MODEL TESTS
# =============================================================================

@pytest.mark.auth
@pytest.mark.unit
class TestApiKeyModel:
    """Tests for the ApiKey model."""
    
    def test_api_key_creation(self):
        """Test creating an API key."""
        from visionbox.auth.models import ApiKey, UserRole
        
        api_key = ApiKey(
            key_id="key-123",
            key_hash="hash123",
            name="Test Key",
            user_id="user-123",
            roles=[UserRole.API_USER],
        )
        
        assert api_key.key_id == "key-123"
        assert api_key.name == "Test Key"
    
    def test_api_key_expiration(self):
        """Test API key expiration."""
        from visionbox.auth.models import ApiKey
        
        # Expired key
        expired_key = ApiKey(
            key_id="key-expired",
            key_hash="hash",
            name="Expired",
            user_id="user-123",
            expires_at=datetime.utcnow() - timedelta(days=1),
        )
        assert expired_key.is_expired
        
        # Valid key
        valid_key = ApiKey(
            key_id="key-valid",
            key_hash="hash",
            name="Valid",
            user_id="user-123",
            expires_at=datetime.utcnow() + timedelta(days=1),
        )
        assert not valid_key.is_expired
    
    def test_api_key_scope_check(self):
        """Test API key scope checking."""
        from visionbox.auth.models import ApiKey
        
        # Key with specific scopes
        key = ApiKey(
            key_id="key-123",
            key_hash="hash",
            name="Scoped Key",
            user_id="user-123",
            scopes=["pipelines:read", "models:*"],
        )
        
        assert key.has_scope("pipelines:read")
        assert key.has_scope("models:read")  # Wildcard match
        assert key.has_scope("models:write")  # Wildcard match
        assert not key.has_scope("events:read")
    
    def test_api_key_empty_scopes(self):
        """Test API key with empty scopes (full access)."""
        from visionbox.auth.models import ApiKey
        
        key = ApiKey(
            key_id="key-123",
            key_hash="hash",
            name="Full Access",
            user_id="user-123",
            scopes=[],  # Empty = full access
        )
        
        assert key.has_scope("anything")
        assert key.has_scope("pipelines:write")


# =============================================================================
# API KEY MANAGEMENT TESTS
# =============================================================================

@pytest.mark.auth
@pytest.mark.unit
class TestApiKeyManagement:
    """Tests for API key management functions."""
    
    def test_generate_api_key(self):
        """Test generating an API key."""
        from visionbox.auth.middleware import generate_api_key
        from visionbox.auth.models import UserRole
        
        raw_key, api_key = generate_api_key(
            name="Test Key",
            user_id="user-123",
            roles=[UserRole.API_USER],
        )
        
        assert raw_key.startswith("vb_")
        assert len(raw_key) > 20
        assert api_key.name == "Test Key"
        assert api_key.user_id == "user-123"
    
    def test_revoke_api_key(self):
        """Test revoking an API key."""
        from visionbox.auth.middleware import generate_api_key, revoke_api_key
        
        raw_key, api_key = generate_api_key(
            name="To Revoke",
            user_id="user-123",
        )
        
        # Revoke
        result = revoke_api_key(api_key.key_id)
        assert result
        assert api_key.disabled
    
    def test_list_api_keys(self):
        """Test listing API keys."""
        from visionbox.auth.middleware import generate_api_key, list_api_keys
        
        # Generate a key
        generate_api_key(
            name="Listed Key",
            user_id="user-list-test",
        )
        
        # List keys for user
        keys = list_api_keys(user_id="user-list-test")
        assert len(keys) >= 1


# =============================================================================
# FIREBASE TESTS
# =============================================================================

@pytest.mark.auth
@pytest.mark.unit
class TestFirebaseIntegration:
    """Tests for Firebase integration."""
    
    @pytest.mark.asyncio
    async def test_mock_token_verification(self):
        """Test token verification in mock mode."""
        from visionbox.auth.firebase import verify_firebase_token
        
        # In test mode without Firebase initialized, should return mock claims
        claims = await verify_firebase_token("mock-token")
        
        assert claims is not None
        assert "uid" in claims
        assert "email" in claims
