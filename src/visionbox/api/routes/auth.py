"""
VisionBox API - Auth Routes

Authentication endpoints for login, token refresh, and API key management.
"""

from fastapi import APIRouter, HTTPException, Depends, status
from pydantic import BaseModel, EmailStr
from typing import List, Optional
from datetime import datetime, timedelta

from visionbox.auth import (
    require_auth, require_roles, get_current_user,
    User, UserRole,
)
from visionbox.auth.middleware import generate_api_key, revoke_api_key, list_api_keys
from visionbox.auth.firebase import get_user_by_uid, set_user_roles

router = APIRouter()


# =============================================================================
# SCHEMAS
# =============================================================================

class TokenInfo(BaseModel):
    uid: str
    email: Optional[str]
    display_name: Optional[str]
    roles: List[str]
    expires_at: Optional[datetime]


class UserResponse(BaseModel):
    uid: str
    email: Optional[str]
    display_name: Optional[str]
    roles: List[str]
    is_admin: bool


class UpdateRolesRequest(BaseModel):
    roles: List[str]


class CreateApiKeyRequest(BaseModel):
    name: str
    scopes: Optional[List[str]] = None
    expires_in_days: Optional[int] = None


class ApiKeyResponse(BaseModel):
    key_id: str
    name: str
    created_at: datetime
    expires_at: Optional[datetime]
    scopes: List[str]
    last_used_at: Optional[datetime]


class ApiKeyCreatedResponse(BaseModel):
    key: str  # Only shown once!
    key_id: str
    name: str
    expires_at: Optional[datetime]
    warning: str = "Store this key securely. It will not be shown again."


# =============================================================================
# PUBLIC ROUTES
# =============================================================================

@router.get("/verify")
async def verify_token(user: Optional[User] = Depends(get_current_user)):
    """Verify current authentication token."""
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing token",
        )
    
    return TokenInfo(
        uid=user.uid,
        email=user.email,
        display_name=user.display_name,
        roles=[r.value for r in user.roles],
        expires_at=user.token_exp,
    )


@router.get("/me", response_model=UserResponse)
async def get_current_user_info(user: User = Depends(require_auth())):
    """Get current user information."""
    return UserResponse(
        uid=user.uid,
        email=user.email,
        display_name=user.display_name,
        roles=[r.value for r in user.roles],
        is_admin=user.is_admin,
    )


# =============================================================================
# API KEY ROUTES
# =============================================================================

@router.get("/api-keys", response_model=List[ApiKeyResponse])
async def list_user_api_keys(user: User = Depends(require_auth())):
    """List API keys for current user."""
    keys = list_api_keys(user.uid)
    
    return [
        ApiKeyResponse(
            key_id=k.key_id,
            name=k.name,
            created_at=k.created_at,
            expires_at=k.expires_at,
            scopes=k.scopes,
            last_used_at=k.last_used_at,
        )
        for k in keys if not k.disabled
    ]


@router.post("/api-keys", response_model=ApiKeyCreatedResponse)
async def create_api_key(
    request: CreateApiKeyRequest,
    user: User = Depends(require_auth()),
):
    """Create a new API key."""
    expires_at = None
    if request.expires_in_days:
        expires_at = datetime.utcnow() + timedelta(days=request.expires_in_days)
    
    raw_key, api_key = generate_api_key(
        name=request.name,
        user_id=user.uid,
        roles=user.roles,  # Inherit user's roles
        scopes=request.scopes,
        expires_at=expires_at,
    )
    
    return ApiKeyCreatedResponse(
        key=raw_key,
        key_id=api_key.key_id,
        name=api_key.name,
        expires_at=api_key.expires_at,
    )


@router.delete("/api-keys/{key_id}")
async def delete_api_key(
    key_id: str,
    user: User = Depends(require_auth()),
):
    """Revoke an API key."""
    # Check ownership
    keys = list_api_keys(user.uid)
    if not any(k.key_id == key_id for k in keys):
        if not user.is_admin:
            raise HTTPException(status_code=404, detail="API key not found")
    
    if revoke_api_key(key_id):
        return {"message": "API key revoked"}
    else:
        raise HTTPException(status_code=404, detail="API key not found")


# =============================================================================
# ADMIN ROUTES
# =============================================================================

@router.get("/users/{uid}", response_model=UserResponse)
async def get_user(
    uid: str,
    admin: User = Depends(require_roles(UserRole.ADMIN)),
):
    """Get user by UID (admin only)."""
    user_data = await get_user_by_uid(uid)
    
    if not user_data:
        raise HTTPException(status_code=404, detail="User not found")
    
    roles = user_data.get("custom_claims", {}).get("roles", ["viewer"])
    
    return UserResponse(
        uid=user_data["uid"],
        email=user_data.get("email"),
        display_name=user_data.get("display_name"),
        roles=roles,
        is_admin="admin" in roles,
    )


@router.put("/users/{uid}/roles")
async def update_user_roles(
    uid: str,
    request: UpdateRolesRequest,
    admin: User = Depends(require_roles(UserRole.ADMIN)),
):
    """Update user roles (admin only)."""
    # Validate roles
    valid_roles = [r.value for r in UserRole]
    for role in request.roles:
        if role not in valid_roles:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid role: {role}. Valid roles: {valid_roles}",
            )
    
    success = await set_user_roles(uid, request.roles)
    
    if not success:
        raise HTTPException(status_code=500, detail="Failed to update roles")
    
    return {"message": f"Roles updated for user {uid}", "roles": request.roles}


@router.get("/admin/api-keys", response_model=List[ApiKeyResponse])
async def list_all_api_keys(
    admin: User = Depends(require_roles(UserRole.ADMIN)),
):
    """List all API keys (admin only)."""
    keys = list_api_keys()
    
    return [
        ApiKeyResponse(
            key_id=k.key_id,
            name=k.name,
            created_at=k.created_at,
            expires_at=k.expires_at,
            scopes=k.scopes,
            last_used_at=k.last_used_at,
        )
        for k in keys
    ]
