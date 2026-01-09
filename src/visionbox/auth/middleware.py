"""
VisionBox Auth - Middleware

FastAPI middleware and dependencies for authentication.
"""

import hashlib
import secrets
from datetime import datetime
from typing import Optional, List, Callable
from functools import wraps
import structlog

from fastapi import Request, HTTPException, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials, APIKeyHeader

from .firebase import verify_firebase_token, verify_custom_token
from .models import User, UserRole, ApiKey

logger = structlog.get_logger(__name__)


# Security schemes
bearer_scheme = HTTPBearer(auto_error=False)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


# In-memory API key store (replace with database in production)
_api_keys: dict[str, ApiKey] = {}


# =============================================================================
# DEPENDENCIES
# =============================================================================

async def get_current_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    api_key: Optional[str] = Depends(api_key_header),
) -> Optional[User]:
    """
    Get current authenticated user from request.
    
    Supports:
    - Firebase ID tokens (Bearer auth)
    - Custom JWT tokens (Bearer auth)
    - API keys (X-API-Key header)
    """
    # Try Bearer token first
    if credentials:
        return await _authenticate_bearer(credentials.credentials)
    
    # Try API key
    if api_key:
        return await _authenticate_api_key(api_key)
    
    # No credentials provided
    return None


async def _authenticate_bearer(token: str) -> Optional[User]:
    """Authenticate with Bearer token."""
    # Try Firebase token first
    claims = await verify_firebase_token(token)
    
    if claims:
        roles = claims.get("roles", ["viewer"])
        if isinstance(roles, str):
            roles = [roles]
        
        return User(
            uid=claims.get("uid", ""),
            email=claims.get("email"),
            display_name=claims.get("name"),
            roles=[UserRole(r) for r in roles if r in UserRole.__members__.values()],
            custom_claims=claims,
            token_exp=datetime.fromtimestamp(claims.get("exp", 0)) if claims.get("exp") else None,
        )
    
    # Try custom JWT token
    claims = await verify_custom_token(token)
    
    if claims:
        roles = claims.get("roles", ["api_user"])
        if isinstance(roles, str):
            roles = [roles]
        
        return User(
            uid=claims.get("sub", ""),
            email=claims.get("email"),
            roles=[UserRole(r) for r in roles if r in UserRole.__members__.values()],
            token_exp=datetime.fromtimestamp(claims.get("exp", 0)) if claims.get("exp") else None,
        )
    
    return None


async def _authenticate_api_key(key: str) -> Optional[User]:
    """Authenticate with API key."""
    key_hash = hashlib.sha256(key.encode()).hexdigest()
    
    # Look up API key
    api_key = None
    for stored_key in _api_keys.values():
        if stored_key.key_hash == key_hash:
            api_key = stored_key
            break
    
    if not api_key:
        return None
    
    # Check if expired or disabled
    if api_key.disabled or api_key.is_expired:
        return None
    
    # Update last used
    api_key.last_used_at = datetime.utcnow()
    
    return User(
        uid=api_key.user_id,
        roles=api_key.roles,
        custom_claims={"api_key_id": api_key.key_id, "scopes": api_key.scopes},
    )


def require_auth(func: Callable = None):
    """
    Dependency that requires authentication.
    
    Usage:
        @app.get("/protected")
        async def protected(user: User = Depends(require_auth)):
            return {"user": user.uid}
    """
    async def _require_auth(
        request: Request,
        credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
        api_key: Optional[str] = Depends(api_key_header),
    ) -> User:
        user = await get_current_user(request, credentials, api_key)
        
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Not authenticated",
                headers={"WWW-Authenticate": "Bearer"},
            )
        
        if user.disabled:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="User account is disabled",
            )
        
        # Attach user to request state for later use
        request.state.user = user
        
        return user
    
    return _require_auth


def require_roles(*roles: UserRole):
    """
    Dependency that requires specific roles.
    
    Usage:
        @app.post("/admin")
        async def admin_only(user: User = Depends(require_roles(UserRole.ADMIN))):
            return {"admin": True}
    """
    async def _require_roles(
        user: User = Depends(require_auth()),
    ) -> User:
        if not user.has_any_role(*roles):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Required roles: {[r.value for r in roles]}",
            )
        return user
    
    return _require_roles


def require_scope(scope: str):
    """
    Dependency that requires a specific scope (for API keys).
    
    Usage:
        @app.get("/pipelines")
        async def list_pipelines(user: User = Depends(require_scope("pipelines:read"))):
            ...
    """
    async def _require_scope(
        user: User = Depends(require_auth()),
    ) -> User:
        # Check if user has scope in custom claims
        scopes = user.custom_claims.get("scopes", [])
        
        # Empty scopes = full access
        if not scopes:
            return user
        
        # Check scope
        resource = scope.split(":")[0]
        if scope not in scopes and f"{resource}:*" not in scopes and "*" not in scopes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Required scope: {scope}",
            )
        
        return user
    
    return _require_scope


# =============================================================================
# MIDDLEWARE
# =============================================================================

class AuthMiddleware:
    """
    ASGI middleware for authentication.
    
    Extracts and validates credentials from requests,
    attaches user to request state.
    """
    
    def __init__(self, app, exclude_paths: Optional[List[str]] = None):
        self.app = app
        self.exclude_paths = exclude_paths or [
            "/",
            "/api/docs",
            "/api/redoc",
            "/api/openapi.json",
            "/api/v1/health",
            "/api/v1/ready",
        ]
    
    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        
        # Check if path is excluded
        path = scope.get("path", "")
        if any(path.startswith(p) for p in self.exclude_paths):
            await self.app(scope, receive, send)
            return
        
        # Extract and validate token
        headers = dict(scope.get("headers", []))
        auth_header = headers.get(b"authorization", b"").decode()
        api_key = headers.get(b"x-api-key", b"").decode()
        
        user = None
        
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]
            user = await _authenticate_bearer(token)
        elif api_key:
            user = await _authenticate_api_key(api_key)
        
        # Attach user to scope
        if "state" not in scope:
            scope["state"] = {}
        scope["state"]["user"] = user
        
        await self.app(scope, receive, send)


# =============================================================================
# API KEY MANAGEMENT
# =============================================================================

def generate_api_key(
    name: str,
    user_id: str,
    roles: Optional[List[UserRole]] = None,
    scopes: Optional[List[str]] = None,
    expires_at: Optional[datetime] = None,
) -> tuple[str, ApiKey]:
    """
    Generate a new API key.
    
    Returns:
        Tuple of (raw_key, ApiKey object)
    """
    # Generate secure random key
    raw_key = f"vb_{secrets.token_urlsafe(32)}"
    key_hash = hashlib.sha256(raw_key.encode()).hexdigest()
    key_id = secrets.token_hex(8)
    
    api_key = ApiKey(
        key_id=key_id,
        key_hash=key_hash,
        name=name,
        user_id=user_id,
        roles=roles or [UserRole.API_USER],
        scopes=scopes or [],
        expires_at=expires_at,
    )
    
    # Store in memory (replace with database)
    _api_keys[key_id] = api_key
    
    logger.info(f"Generated API key: {name} for user {user_id}")
    
    return raw_key, api_key


def revoke_api_key(key_id: str) -> bool:
    """Revoke an API key."""
    if key_id in _api_keys:
        _api_keys[key_id].disabled = True
        logger.info(f"Revoked API key: {key_id}")
        return True
    return False


def list_api_keys(user_id: Optional[str] = None) -> List[ApiKey]:
    """List API keys, optionally filtered by user."""
    keys = list(_api_keys.values())
    if user_id:
        keys = [k for k in keys if k.user_id == user_id]
    return keys
