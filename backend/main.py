"""
================================================================================
FastAPI Backend (`backend/main.py`)
================================================================================
Exposes:
  - Public routes:
      * GET  /health
      * POST /api/auth/register
      * POST /api/auth/login
  - Protected routes (require `Authorization: Bearer <token>`):
      * GET  /api/auth/me
      * POST /api/text-to-text
      * POST /api/text-to-image
      * POST /api/image-to-text
      * POST /api/speech-to-text
      * POST /api/text-to-speech

How to Run (from the `genai_chatbot` folder):
    uvicorn backend.main:app --reload

Interactive API Docs (Swagger UI):
    http://127.0.0.1:8000/docs
================================================================================
"""

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from backend.config import (
    ANTHROPIC_API_KEY,
    CLAUDE_MODEL,
    GEMINI_IMAGE_MODEL,
    GEMINI_TEXT_MODEL,
    GEMINI_TTS_MODEL,
    GOOGLE_API_KEY,
)
from backend.database import init_db
from backend.schemas import (
    HealthResponse,
    LoginRequest,
    RegisterRequest,
    TextResponse,
    TextToImageRequest,
    TextToSpeechRequest,
    TextToTextRequest,
    UserProfile,
)
from backend.services import auth_service, claude_service, gemini_service


# ==============================================================================
# STEP 1: FastAPI Startup Lifespan (Auto-creates `data/users.db`) & CORS
# ==============================================================================
@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize the SQLite database table automatically when the server starts."""
    init_db()
    yield


app = FastAPI(
    title="Multimodal Chatbot API",
    description="Beginner-friendly FastAPI backend with SQLite Auth + Gemini & Claude.",
    version="2.0.0",
    lifespan=lifespan,
)

# CORS allows the Streamlit frontend on :8501 to talk to this backend on :8000
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================================
# HEALTH CHECK (Public)
# ==============================================================================
@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """Return server status and which API keys/models are configured."""
    return HealthResponse(
        status="ok",
        gemini_configured=bool(GOOGLE_API_KEY and GOOGLE_API_KEY != "your_google_api_key_here"),
        claude_configured=bool(ANTHROPIC_API_KEY),
        models={
            "gemini_text": GEMINI_TEXT_MODEL,
            "gemini_image": GEMINI_IMAGE_MODEL,
            "gemini_tts": GEMINI_TTS_MODEL,
            "claude": CLAUDE_MODEL,
        },
    )


# ==============================================================================
# AUTHENTICATION ROUTES (Register, Login, Profile)
# ==============================================================================
@app.post(
    "/api/auth/register",
    response_model=UserProfile,
    status_code=status.HTTP_201_CREATED,
    tags=["Auth"],
)
def api_register(req: RegisterRequest) -> UserProfile:
    """Create a new user account in SQLite with a salted PBKDF2 password hash."""
    try:
        user = auth_service.register_user(
            username=req.username,
            email=req.email,
            full_name=req.full_name,
            password=req.password,
        )
        return UserProfile(**user)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@app.post("/api/auth/login", response_model=UserProfile, tags=["Auth"])
def api_login(req: LoginRequest) -> UserProfile:
    """Verify username/email + password and return the user's profile."""
    user = auth_service.authenticate_user(
        identifier=req.identifier,
        password=req.password,
    )
    return UserProfile(**user)


@app.get("/api/auth/me", response_model=UserProfile, tags=["Auth"])
def api_me(current_user: dict = Depends(auth_service.get_current_user)) -> UserProfile:
    """Return the currently logged-in user's profile (requires valid Bearer token)."""
    return UserProfile(**current_user)


# ==============================================================================
# USE CASE 1: POST /api/text-to-text (Protected)
# ==============================================================================
@app.post("/api/text-to-text", response_model=TextResponse, tags=["Multimodal"])
def api_text_to_text(
    req: TextToTextRequest,
    current_user: dict = Depends(auth_service.get_current_user),
) -> TextResponse:
    """Accept conversation history (JSON) and return the assistant's reply."""
    try:
        messages = [m.model_dump() for m in req.messages]
        if req.provider == "claude":
            reply = claude_service.text_to_text(messages)
        else:
            reply = gemini_service.text_to_text(messages)
        return TextResponse(text=reply)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ==============================================================================
# USE CASE 2: POST /api/text-to-image (Protected)
# ==============================================================================
@app.post("/api/text-to-image", tags=["Multimodal"])
def api_text_to_image(
    req: TextToImageRequest,
    current_user: dict = Depends(auth_service.get_current_user),
) -> Response:
    """Accept a text prompt (JSON) and return raw generated image bytes."""
    try:
        if req.provider == "claude":
            image_bytes, mime_type = claude_service.text_to_image(req.prompt)
        else:
            image_bytes, mime_type = gemini_service.text_to_image(req.prompt)
        return Response(content=image_bytes, media_type=mime_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ==============================================================================
# USE CASE 3: POST /api/image-to-text (Protected)
# ==============================================================================
@app.post("/api/image-to-text", response_model=TextResponse, tags=["Multimodal"])
async def api_image_to_text(
    file: UploadFile = File(...),
    question: str = Form("Describe this image in detail."),
    provider: str = Form("gemini"),
    current_user: dict = Depends(auth_service.get_current_user),
) -> TextResponse:
    """Accept an uploaded image + question (multipart form) and return text analysis."""
    try:
        image_bytes = await file.read()
        if provider == "claude":
            answer = claude_service.image_to_text(
                image_bytes=image_bytes,
                mime_type=file.content_type or "image/png",
                question=question,
            )
        else:
            answer = gemini_service.image_to_text(
                image_bytes=image_bytes,
                question=question,
            )
        return TextResponse(text=answer)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ==============================================================================
# USE CASE 4: POST /api/speech-to-text (Protected)
# ==============================================================================
@app.post("/api/speech-to-text", response_model=TextResponse, tags=["Multimodal"])
async def api_speech_to_text(
    file: UploadFile = File(...),
    task: str = Form("Transcribe only"),
    provider: str = Form("gemini"),
    current_user: dict = Depends(auth_service.get_current_user),
) -> TextResponse:
    """Accept recorded/uploaded audio + task (multipart form) and return text."""
    try:
        audio_bytes = await file.read()
        mime_type = file.content_type or "audio/wav"
        if provider == "claude":
            result = claude_service.speech_to_text(
                audio_bytes=audio_bytes,
                mime_type=mime_type,
                task=task,
            )
        else:
            result = gemini_service.speech_to_text(
                audio_bytes=audio_bytes,
                mime_type=mime_type,
                task=task,
            )
        return TextResponse(text=result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ==============================================================================
# USE CASE 5: POST /api/text-to-speech (Protected)
# ==============================================================================
@app.post("/api/text-to-speech", tags=["Multimodal"])
def api_text_to_speech(
    req: TextToSpeechRequest,
    current_user: dict = Depends(auth_service.get_current_user),
) -> Response:
    """Accept text + voice (JSON) and return raw WAV (Gemini) or MP3 (Claude) audio."""
    try:
        if req.provider == "claude":
            audio_bytes, mime_type = claude_service.text_to_speech(req.text, req.voice)
        else:
            audio_bytes, mime_type = gemini_service.text_to_speech(req.text, req.voice)
        return Response(content=audio_bytes, media_type=mime_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
