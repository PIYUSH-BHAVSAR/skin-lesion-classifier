"""
JWT Middleware for FastAPI
- Extract JWT from Authorization header
- Validate token
- Dependency injection for protected endpoints
"""

import logging
from typing import Optional, Dict, Any
from functools import wraps

from fastapi import Depends, HTTPException, Request, status

from src.api.auth import jwt_manager

logger = logging.getLogger(__name__)


async def extract_jwt(request: Request) -> Dict[str, Any]:
    """
    FastAPI dependency to extract and validate JWT from request.
    Use with: @app.post("/endpoint") async def endpoint(current_user = Depends(extract_jwt))
    """
    auth_header = request.headers.get("Authorization")

    if not auth_header:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header",
            headers={"WWW-Authenticate": "Bearer"}
        )

    try:
        scheme, token = auth_header.split(" ")
        if scheme.lower() != "bearer":
            raise ValueError("Invalid scheme")
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header format. Use: Bearer <token>",
            headers={"WWW-Authenticate": "Bearer"}
        )

    # Verify token
    user_data = jwt_manager.verify_token(token)

    return user_data


def require_role(*allowed_roles: str):
    """
    FastAPI dependency factory to check if user has one of the allowed roles.
    Use with: @app.post("/admin-only") async def endpoint(current_user = Depends(require_role("admin")))
    """
    async def check_role(current_user: Dict[str, Any] = Depends(extract_jwt)):
        user_role = current_user.get("role", "patient")

        if user_role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access denied. Required role(s): {', '.join(allowed_roles)}"
            )

        return current_user

    return check_role


async def extract_jwt_optional(request: Request) -> Optional[Dict[str, Any]]:
    """
    Optional JWT extraction — returns None if token is missing/invalid.
    Use for endpoints that work both authenticated and unauthenticated.
    """
    auth_header = request.headers.get("Authorization")

    if not auth_header:
        return None

    try:
        scheme, token = auth_header.split(" ")
        if scheme.lower() != "bearer":
            return None

        user_data = jwt_manager.verify_token(token)
        return user_data

    except HTTPException:
        return None
    except Exception:
        return None


def require_jwt(func):
    """
    Decorator to require JWT on endpoint (alternative to Depends pattern).
    Use with: @require_jwt async def endpoint(request: Request, current_user: dict):
    """
    @wraps(func)
    async def wrapper(request: Request, *args, **kwargs):
        auth_header = request.headers.get("Authorization")

        if not auth_header:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing Authorization header"
            )

        try:
            scheme, token = auth_header.split(" ")
            if scheme.lower() != "bearer":
                raise ValueError()

            current_user = jwt_manager.verify_token(token)
            kwargs["current_user"] = current_user

        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid Authorization header format"
            )

        return await func(request, *args, **kwargs)

    return wrapper
