"""
VisionBox Auth - Firebase Integration

Firebase Admin SDK initialization and token verification.
"""

import os
from pathlib import Path
from typing import Optional, Dict, Any
import structlog

logger = structlog.get_logger(__name__)

# Firebase Admin SDK
_firebase_app = None


def get_firebase_app():
    """Get or initialize Firebase Admin app."""
    global _firebase_app
    
    if _firebase_app is not None:
        return _firebase_app
    
    try:
        import firebase_admin
        from firebase_admin import credentials
        
        # Check if already initialized
        try:
            _firebase_app = firebase_admin.get_app()
            return _firebase_app
        except ValueError:
            pass  # Not initialized yet
        
        # Try different credential sources
        cred = None
        
        # 1. Service Account JSON file path from env
        sa_path = os.getenv("FIREBASE_SERVICE_ACCOUNT_PATH")
        if sa_path and Path(sa_path).exists():
            cred = credentials.Certificate(sa_path)
            logger.info("Firebase initialized from service account file")
        
        # 2. Service Account JSON content from env
        elif os.getenv("FIREBASE_SERVICE_ACCOUNT_KEY"):
            import json
            sa_dict = json.loads(os.getenv("FIREBASE_SERVICE_ACCOUNT_KEY"))
            cred = credentials.Certificate(sa_dict)
            logger.info("Firebase initialized from service account JSON env var")
        
        # 3. Application Default Credentials (for GCP environments)
        else:
            cred = credentials.ApplicationDefault()
            logger.info("Firebase initialized with Application Default Credentials")
        
        _firebase_app = firebase_admin.initialize_app(cred)
        logger.info("Firebase Admin SDK initialized successfully")
        return _firebase_app
        
    except ImportError:
        logger.warning(
            "firebase-admin not installed. "
            "Install with: pip install firebase-admin"
        )
        return None
    except Exception as e:
        logger.error(f"Failed to initialize Firebase: {e}")
        return None


# Lazy initialization
firebase_app = property(lambda self: get_firebase_app())


async def verify_firebase_token(token: str) -> Optional[Dict[str, Any]]:
    """
    Verify a Firebase ID token.
    
    Args:
        token: Firebase ID token from client
    
    Returns:
        Decoded token claims or None if invalid
    """
    app = get_firebase_app()
    if app is None:
        logger.warning("Firebase not initialized, skipping token verification")
        # Return mock user for development
        return _mock_token_claims()
    
    try:
        from firebase_admin import auth
        
        decoded = auth.verify_id_token(token, app)
        
        logger.debug(
            "Token verified",
            uid=decoded.get("uid"),
            email=decoded.get("email"),
        )
        
        return decoded
        
    except Exception as e:
        logger.warning(f"Token verification failed: {e}")
        return None


async def verify_custom_token(token: str) -> Optional[Dict[str, Any]]:
    """
    Verify a custom JWT token (for API keys or inter-service auth).
    
    Args:
        token: JWT token
    
    Returns:
        Decoded claims or None if invalid
    """
    try:
        import jwt
        from visionbox.core import get_settings
        
        settings = get_settings()
        secret = settings.api.secret_key
        
        decoded = jwt.decode(
            token,
            secret,
            algorithms=["HS256"],
            options={"require": ["exp", "sub"]},
        )
        
        return decoded
        
    except Exception as e:
        logger.warning(f"Custom token verification failed: {e}")
        return None


def _mock_token_claims() -> Dict[str, Any]:
    """Return mock token claims for development."""
    return {
        "uid": "dev-user-123",
        "email": "dev@visionbox.local",
        "name": "Development User",
        "roles": ["admin"],
        "iat": 0,
        "exp": 9999999999,
    }


async def get_user_by_uid(uid: str) -> Optional[Dict[str, Any]]:
    """Get user record from Firebase."""
    app = get_firebase_app()
    if app is None:
        return None
    
    try:
        from firebase_admin import auth
        
        user = auth.get_user(uid, app)
        
        return {
            "uid": user.uid,
            "email": user.email,
            "display_name": user.display_name,
            "disabled": user.disabled,
            "custom_claims": user.custom_claims or {},
        }
        
    except Exception as e:
        logger.warning(f"Failed to get user: {e}")
        return None


async def set_user_roles(uid: str, roles: list) -> bool:
    """Set custom claims (roles) for a user."""
    app = get_firebase_app()
    if app is None:
        return False
    
    try:
        from firebase_admin import auth
        
        auth.set_custom_user_claims(uid, {"roles": roles}, app)
        logger.info(f"Updated roles for user {uid}: {roles}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to set user roles: {e}")
        return False
