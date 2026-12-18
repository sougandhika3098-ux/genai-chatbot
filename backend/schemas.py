"""
================================================================================
Pydantic Schemas (`backend/schemas.py`)
================================================================================
FastAPI uses Pydantic models to:
  1. Automatically validate incoming JSON requests from the Streamlit frontend.
  2. Automatically generate interactive API docs at http://127.0.0.1:8000/docs.
  3. Guarantee every response follows a clean, predictable JSON structure.
================================================================================
"""

from typing import Literal
from pydantic import BaseModel, Field

# Supported AI providers selectable from the Streamlit sidebar
ProviderType = Literal["gemini", "claude"]


# ==============================================================================
# AUTHENTICATION SCHEMAS
# ==============================================================================
class RegisterRequest(BaseModel):
    """Request body for POST /api/auth/register."""

    username: str = Field(..., min_length=3, max_length=50, description="Unique login handle.")
    email: str = Field(..., min_length=5, max_length=120, description="Unique email address.")
    full_name: str = Field(..., min_length=2, max_length=100, description="Display name shown in sidebar.")
    password: str = Field(..., min_length=6, max_length=128, description="Password (at least 6 characters).")


class LoginRequest(BaseModel):
    """Request body for POST /api/auth/login (accepts username OR email)."""

    identifier: str = Field(..., min_length=3, description="Username or email address.")
    password: str = Field(..., min_length=1, description="Account password.")


class UserProfile(BaseModel):
    """Public user data returned by the API (never includes `password_hash`)."""

    id: int
    username: str
    email: str
    full_name: str
    role: str
    is_active: bool
    created_at: str


class TokenResponse(BaseModel):
    """Response returned by POST /api/auth/login containing the JWT token."""

    access_token: str
    token_type: str = "bearer"
    user: UserProfile


# ==============================================================================
# MULTIMODAL CHATBOT SCHEMAS
# ==============================================================================
class ChatMessage(BaseModel):
    """A single message in the conversation history."""

    role: Literal["user", "assistant"]
    content: str


class TextToTextRequest(BaseModel):
    """Request body for Use Case 1: Text -> Text chatbot."""

    messages: list[ChatMessage]
    provider: ProviderType = "gemini"


class TextToImageRequest(BaseModel):
    """Request body for Use Case 2: Text -> Image generation."""

    prompt: str = Field(..., min_length=1, description="Description of the image to generate.")
    provider: ProviderType = "gemini"


class TextToSpeechRequest(BaseModel):
    """Request body for Use Case 5: Text -> Speech synthesis."""

    text: str = Field(..., min_length=1, description="Text to convert into spoken audio.")
    voice: str = Field(default="Kore", description="Gemini voice name (ignored by gTTS).")
    provider: ProviderType = "gemini"


class TextResponse(BaseModel):
    """Standard JSON response for text-returning endpoints (Use Cases 1, 3, and 4)."""

    text: str


class HealthResponse(BaseModel):
    """Response returned by GET /health so the frontend can check backend status."""

    status: str
    gemini_configured: bool
    claude_configured: bool
    models: dict[str, str]
