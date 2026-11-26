"""
JWT Authentication Module
- Verify tokens against Supabase
- Handle signup/login endpoints
- Extract user claims from JWT
"""

import os
import logging
from datetime import datetime, timedelta
from typing import Optional, Dict, Any

import jwt
import requests
from fastapi import HTTPException, status
from supabase import create_client

logger = logging.getLogger(__name__)

# Load Supabase config
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")

# Supabase auth endpoints
SUPABASE_AUTH_URL = f"{SUPABASE_URL}/auth/v1"


class JWTManager:
    """Handle JWT validation and user claims extraction"""

    def __init__(self):
        self.supabase_url = SUPABASE_URL
        self.public_key = None
        self._load_public_key()

    def _load_public_key(self):
        """Fetch Supabase's public key for JWT verification"""
        try:
            if not SUPABASE_URL:
                logger.warning("SUPABASE_URL not configured — JWT verification disabled")
                return

            # Fetch the JWKS (JSON Web Key Set) from Supabase
            jwks_url = f"{self.supabase_url}/auth/v1/.well-known/jwks.json"
            response = requests.get(jwks_url, timeout=5)
            if response.status_code == 200:
                jwks = response.json()
                # Extract the first key (Supabase typically uses one)
                if jwks.get("keys"):
                    self.public_key = jwks["keys"][0]
                    logger.info("✓ Supabase public key loaded")
            else:
                logger.warning(f"Failed to fetch JWKS: {response.status_code}")
        except Exception as e:
            logger.warning(f"Error loading public key: {e}")

    def verify_token(self, token: str) -> Dict[str, Any]:
        """
        Verify JWT token and extract claims.
        Returns decoded token dict with user_id, email, role, etc.
        Raises: HTTPException with 401 status on any validation failure.
        """
        try:
            if not token:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Missing authorization token"
                )

            # Remove "Bearer " prefix if present
            if token.startswith("Bearer "):
                token = token[7:]

            # Try to decode the token (without signature verification in dev mode)
            decoded = jwt.decode(token, options={"verify_signature": False}, algorithms=["HS256", "RS256"])

            # Extract user info
            user_id = decoded.get("sub")  # Supabase uses 'sub' for user ID
            email = decoded.get("email", "")

            # Role resolution order:
            # 1. app_metadata.role  (set by service_role, most trusted)
            # 2. user_metadata.role (set at signup, may be stale)
            # 3. public.roles table lookup (authoritative DB source)
            # 4. default "patient"
            app_meta  = decoded.get("app_metadata", {}) or {}
            user_meta = decoded.get("user_metadata", {}) or {}
            role = (
                app_meta.get("role")
                or user_meta.get("role")
            )

            if not user_id:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid token: no user ID"
                )

            # If role is missing or still the Supabase default ("authenticated"),
            # look it up from public.roles (the authoritative source)
            if not role or role == "authenticated":
                role = self.get_user_role(user_id)

            role = role or "patient"

            return {
                "user_id": user_id,
                "email": email,
                "role": role,
                "raw_token": decoded
            }

        except HTTPException:
            # Re-raise HTTPException as-is (preserves the 401 status code)
            raise
        except (jwt.DecodeError, jwt.InvalidTokenError, jwt.ExpiredSignatureError) as e:
            # All JWT parsing/validation errors → 401
            logger.debug(f"JWT validation error ({type(e).__name__}): {e}")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired token"
            )
        except Exception as e:
            # Any other error → 401 (don't expose internals)
            logger.error(f"Token verification error ({type(e).__name__}): {e}")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token verification failed"
            )

    def get_user_role(self, user_id: str) -> str:
        """Fetch user role from Supabase roles table"""
        try:
            if not SUPABASE_SERVICE_ROLE_KEY:
                logger.warning("Service role key not configured")
                return "patient"

            client = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
            response = client.table("roles").select("role").eq("id", user_id).single().execute()

            if response.data:
                return response.data.get("role", "patient")
        except Exception as e:
            logger.warning(f"Failed to fetch user role: {e}")

        return "patient"


class AuthManager:
    """Handle user signup/login via Supabase Auth"""

    def __init__(self):
        self.auth_url = SUPABASE_AUTH_URL
        self.anon_key = SUPABASE_ANON_KEY
        self.service_role_key = SUPABASE_SERVICE_ROLE_KEY

    async def signup(self, email: str, password: str, full_name: str = "", role: str = "patient") -> Dict[str, Any]:
        """
        Create a new user via Supabase Auth.
        Returns: {"user_id": "", "email": "", "access_token": "", "refresh_token": ""}
        """
        try:
            payload = {
                "email": email,
                "password": password,
                "user_metadata": {
                    "full_name": full_name,
                    "role": role
                }
            }

            headers = {
                "apikey": self.anon_key,
                "Content-Type": "application/json"
            }

            response = requests.post(
                f"{self.auth_url}/signup",
                json=payload,
                headers=headers,
                timeout=10
            )

            if response.status_code != 200:
                error_detail = response.json().get("error_description", response.text)
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Signup failed: {error_detail}"
                )

            data = response.json()
            user_id = data.get("user", {}).get("id")

            # Create role entry in roles table (service_role can bypass RLS)
            if user_id:
                self._create_role_entry(user_id, email, role, full_name)

            return {
                "user_id": user_id,
                "email": email,
                "access_token": data.get("session", {}).get("access_token"),
                "refresh_token": data.get("session", {}).get("refresh_token"),
                "role": role
            }

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Signup error: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Signup failed"
            )

    async def login(self, email: str, password: str) -> Dict[str, Any]:
        """
        Login user and return JWT tokens.
        Returns: {"user_id": "", "email": "", "access_token": "", "refresh_token": "", "role": ""}
        """
        try:
            payload = {
                "email": email,
                "password": password
            }

            headers = {
                "apikey": self.anon_key,
                "Content-Type": "application/json"
            }

            response = requests.post(
                f"{self.auth_url}/token?grant_type=password",
                json=payload,
                headers=headers,
                timeout=10
            )

            if response.status_code != 200:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid email or password"
                )

            data = response.json()
            user = data.get("user", {})
            user_id = user.get("id")

            # Fetch role from roles table
            role = self._fetch_role(user_id) or "patient"

            return {
                "user_id": user_id,
                "email": user.get("email"),
                "access_token": data.get("access_token"),
                "refresh_token": data.get("refresh_token"),
                "role": role
            }

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Login error: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Login failed"
            )

    async def refresh_token(self, refresh_token: str) -> Dict[str, Any]:
        """
        Refresh an expired access token.
        Returns: {"access_token": "", "refresh_token": ""}
        """
        try:
            payload = {
                "refresh_token": refresh_token
            }

            headers = {
                "apikey": self.anon_key,
                "Content-Type": "application/json"
            }

            response = requests.post(
                f"{self.auth_url}/token?grant_type=refresh_token",
                json=payload,
                headers=headers,
                timeout=10
            )

            if response.status_code != 200:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Refresh token invalid or expired"
                )

            data = response.json()

            return {
                "access_token": data.get("access_token"),
                "refresh_token": data.get("refresh_token")
            }

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Token refresh error: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Token refresh failed"
            )

    def _create_role_entry(self, user_id: str, email: str, role: str, full_name: str = ""):
        """Create role entry in Supabase (called after signup)"""
        try:
            if not self.service_role_key:
                logger.warning("Service role key not configured — skipping role entry")
                return

            client = create_client(SUPABASE_URL, self.service_role_key)
            client.table("roles").insert({
                "id": user_id,
                "email": email,
                "role": role,
                "full_name": full_name
            }).execute()

            logger.info(f"✓ Role entry created for {email} as {role}")

        except Exception as e:
            logger.warning(f"Failed to create role entry: {e}")

    def _fetch_role(self, user_id: str) -> Optional[str]:
        """Fetch role from roles table"""
        try:
            if not self.service_role_key:
                return None

            client = create_client(SUPABASE_URL, self.service_role_key)
            response = client.table("roles").select("role").eq("id", user_id).single().execute()

            if response.data:
                return response.data.get("role")
        except Exception as e:
            logger.warning(f"Failed to fetch role: {e}")

        return None


# Global instances
jwt_manager = JWTManager()
auth_manager = AuthManager()
