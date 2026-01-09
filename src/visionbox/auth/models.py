"""
VisionBox Auth - User Models

User and API key data models.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Dict, Any
from enum import Enum


class UserRole(str, Enum):
    """User roles for access control."""
    ADMIN = "admin"
    OPERATOR = "operator"
    VIEWER = "viewer"
    API_USER = "api_user"


@dataclass
class User:
    """Authenticated user."""
    uid: str
    email: Optional[str] = None
    display_name: Optional[str] = None
    roles: List[UserRole] = field(default_factory=lambda: [UserRole.VIEWER])
    custom_claims: Dict[str, Any] = field(default_factory=dict)
    
    # Metadata
    created_at: Optional[datetime] = None
    last_login: Optional[datetime] = None
    disabled: bool = False
    
    # Token info
    token_exp: Optional[datetime] = None
    
    def has_role(self, role: UserRole) -> bool:
        """Check if user has a specific role."""
        return role in self.roles or UserRole.ADMIN in self.roles
    
    def has_any_role(self, *roles: UserRole) -> bool:
        """Check if user has any of the specified roles."""
        return any(self.has_role(r) for r in roles)
    
    @property
    def is_admin(self) -> bool:
        """Check if user is admin."""
        return UserRole.ADMIN in self.roles


@dataclass
class ApiKey:
    """API key for programmatic access."""
    key_id: str
    key_hash: str  # Hashed API key
    name: str
    user_id: str
    
    # Permissions
    roles: List[UserRole] = field(default_factory=lambda: [UserRole.API_USER])
    scopes: List[str] = field(default_factory=list)  # e.g., ["pipelines:read", "inference:write"]
    
    # Limits
    rate_limit_per_minute: int = 100
    
    # Metadata
    created_at: datetime = field(default_factory=datetime.utcnow)
    expires_at: Optional[datetime] = None
    last_used_at: Optional[datetime] = None
    disabled: bool = False
    
    @property
    def is_expired(self) -> bool:
        """Check if API key is expired."""
        if self.expires_at is None:
            return False
        return datetime.utcnow() > self.expires_at
    
    def has_scope(self, scope: str) -> bool:
        """Check if API key has a specific scope."""
        if not self.scopes:  # Empty scopes = all access
            return True
        
        # Check exact match or wildcard
        resource = scope.split(":")[0]
        return scope in self.scopes or f"{resource}:*" in self.scopes or "*" in self.scopes
