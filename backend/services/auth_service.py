"""
================================================================================
Authentication & Authorization Service (`backend/services/auth_service.py`)
================================================================================
Beginner-friendly security helpers:
  1. Password Hashing : Salted PBKDF2-HMAC-SHA256 (`hashlib.pbkdf2_hmac`) using
                        Python's built-in standard library (format: `salt$hash`).
  2. Basic Auth Guard : `HTTPBasic()` shows ONLY `username` and `password` in
                        Swagger UI's Authorize popup and protects every `/api/*`
                        endpoint via `Depends(get_current_user)`.
================================================================================
"""

import hashlib
import hmac
import secrets
import sqlite3

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from backend.database import (
    create_user,
    get_user_by_username_or_email,
)

# Number of PBKDF2 iterations (higher = harder to brute-force)
PBKDF2_ITERATIONS = 100_000

# FastAPI HTTP Basic Auth: shows ONLY Username and Password in Swagger UI!
basic_auth = HTTPBasic()


# ==============================================================================
# STEP 1: Password Hashing (PBKDF2-HMAC-SHA256)
# ==============================================================================
def hash_password(plain_password: str) -> str:
    """Hash a plain-text password with a random 16-byte salt -> `salt$hash`."""
    salt = secrets.token_hex(16)
    derived_key = hashlib.pbkdf2_hmac(
        "sha256",
        plain_password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return f"{salt}${derived_key.hex()}"


def verify_password(plain_password: str, stored_hash: str) -> bool:
    """Verify a plain-text password against a stored `salt$hash` safely."""
    try:
        salt, expected_hex = stored_hash.split("$", 1)
    except ValueError:
        return False

    derived_key = hashlib.pbkdf2_hmac(
        "sha256",
        plain_password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    # hmac.compare_digest prevents timing attacks
    return hmac.compare_digest(derived_key.hex(), expected_hex)


def to_public_user(user: dict) -> dict:
    """Strip `password_hash` before returning user data to the client."""
    return {
        "id": user["id"],
        "username": user["username"],
        "email": user["email"],
        "full_name": user["full_name"],
        "role": user["role"],
        "is_active": bool(user["is_active"]),
        "created_at": user["created_at"],
    }


# ==============================================================================
# STEP 2: Registration & Login Logic
# ==============================================================================
def register_user(username: str, email: str, full_name: str, password: str) -> dict:
    """Validate input, check duplicates, hash password, and save new user."""
    if "@" not in email or "." not in email.split("@")[-1]:
        raise ValueError("Please enter a valid email address.")

    if get_user_by_username_or_email(username):
        raise ValueError("That username is already taken. Please choose another.")

    if get_user_by_username_or_email(email):
        raise ValueError("An account with that email already exists.")

    pw_hash = hash_password(password)
    try:
        user = create_user(
            username=username,
            email=email,
            full_name=full_name,
            password_hash=pw_hash,
        )
    except sqlite3.IntegrityError as exc:
        raise ValueError("Username or email is already registered.") from exc

    return to_public_user(user)


def authenticate_user(identifier: str, password: str) -> dict:
    """Verify username/email + password against SQLite and return the user profile."""
    user = get_user_by_username_or_email(identifier)
    if not user or not verify_password(password, user["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username/email or password.",
            headers={"WWW-Authenticate": "Basic"},
        )

    if not user["is_active"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This account has been disabled. Please contact an administrator.",
        )

    return to_public_user(user)


# ==============================================================================
# STEP 3: FastAPI Dependency Guard (`Depends(get_current_user)`)
# ==============================================================================
def get_current_user(
    credentials: HTTPBasicCredentials = Depends(basic_auth),
) -> dict:
    """
    FastAPI dependency injected into every protected endpoint.
    Accepts ONLY `username` (or email) and `password` via HTTP Basic Auth.
    """
    return authenticate_user(credentials.username, credentials.password)
