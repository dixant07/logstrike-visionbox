"""
VisionBox Auth Package

Firebase authentication and authorization.
"""

from .firebase import firebase_app, verify_firebase_token
from .middleware import AuthMiddleware, get_current_user, require_auth, require_roles
from .models import User, UserRole, ApiKey

__all__ = [
    "firebase_app",
    "verify_firebase_token",
    "AuthMiddleware",
    "get_current_user",
    "require_auth",
    "require_roles",
    "User",
    "UserRole",
    "ApiKey",
]
