"""
================================================================================
Backend Configuration (`backend/config.py`)
================================================================================
Step-by-step purpose:
  1. Locate and load `genai_chatbot/.env` so secrets stay out of source code.
  2. Read Gemini, Claude, JWT, and SQLite settings from environment variables.
  3. Provide reusable helper functions to create the Gemini (`v1beta`) & Claude clients.
================================================================================
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

# Root folder of the chatbot project (`genai_chatbot/`)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Locate and load genai_chatbot/.env
ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

# --- Google Gemini Settings ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()
GEMINI_TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-3.7-flash")
GEMINI_IMAGE_MODEL = os.getenv("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image")
GEMINI_TTS_MODEL = os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts")
GEMINI_API_VERSION = "v1beta"  # Required for Gemini TTS (`speech_config`)

# --- Anthropic Claude Settings (Optional) ---
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5")

# --- Authentication (JWT) & SQLite Database Settings ---
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "dev-insecure-secret-change-me").strip()
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))

_raw_db_path = Path(os.getenv("SQLITE_DB_PATH", "data/users.db"))
SQLITE_DB_PATH = _raw_db_path if _raw_db_path.is_absolute() else (PROJECT_ROOT / _raw_db_path)

# Cached client instances so we don't recreate them on every HTTP request
_gemini_client = None
_claude_client = None


def get_gemini_client() -> genai.Client:
    """Return a reusable Google GenAI client pinned to `v1beta`."""
    global _gemini_client
    if not GOOGLE_API_KEY or GOOGLE_API_KEY == "your_google_api_key_here":
        raise ValueError(
            "GOOGLE_API_KEY is missing in genai_chatbot/.env. "
            "Get a key at https://aistudio.google.com/apikey."
        )
    if _gemini_client is None:
        _gemini_client = genai.Client(
            api_key=GOOGLE_API_KEY,
            http_options={"api_version": GEMINI_API_VERSION},
        )
    return _gemini_client


def get_claude_client():
    """Return a reusable Anthropic client (imported lazily so Gemini works even without it)."""
    global _claude_client
    if not ANTHROPIC_API_KEY:
        raise ValueError(
            "ANTHROPIC_API_KEY is missing in genai_chatbot/.env. "
            "Add your Anthropic key or switch the provider to Gemini."
        )
    if _claude_client is None:
        from anthropic import Anthropic  # Lazy import

        _claude_client = Anthropic(api_key=ANTHROPIC_API_KEY)
    return _claude_client
