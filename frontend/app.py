"""
================================================================================
Streamlit Frontend (`frontend/app.py`)
================================================================================
Pure UI layer for the Multimodal Chatbot with Login/Register Protection!
  - Before login: Shows ONLY the Login & Register screen (chatbot is locked).
  - After login : Stores the JWT access token in `st.session_state`, displays
                  the user badge + Logout button in the sidebar, and attaches
                  `Authorization: Bearer <token>` to every FastAPI request.

How to Run (in 2 terminals from the `genai_chatbot` folder):
    Terminal 1 (Backend) : uvicorn backend.main:app --reload
    Terminal 2 (Frontend): streamlit run frontend/app.py
================================================================================
"""

# ==============================================================================
# STEP 1: Import Required Libraries
# ==============================================================================
import io
import os
from pathlib import Path

import requests                    # Sends HTTP JSON / multipart requests to FastAPI
import streamlit as st             # Builds the web UI
from dotenv import load_dotenv     # Reads BACKEND_URL from genai_chatbot/.env
from PIL import Image              # Opens images returned by or uploaded to the app


# ==============================================================================
# STEP 2: Load Backend URL & Authentication Helper Functions
# ==============================================================================
# Look for .env in genai_chatbot/ (one folder above `frontend/`)
ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


def extract_error_message(response: requests.Response) -> str:
    """Read FastAPI's JSON `detail` error message cleanly if a request fails."""
    try:
        detail = response.json().get("detail", response.text)
        if isinstance(detail, list):
            # Pydantic validation errors come back as a list of field messages
            return "; ".join(item.get("msg", str(item)) for item in detail)
        return str(detail)
    except Exception:
        return response.text or f"HTTP {response.status_code}"


def basic_auth_credentials() -> tuple[str, str]:
    """Return `(username, password)` stored in session_state for HTTP Basic Auth."""
    return st.session_state["basic_auth"]


def logout_user(message: str | None = None) -> None:
    """Clear login session & chat history, then rerun back to the Login screen."""
    st.session_state.pop("basic_auth", None)
    st.session_state.pop("current_user", None)
    st.session_state.pop("messages", None)
    if message:
        st.session_state["auth_notice"] = message
    st.rerun()


def handle_unauthorized(response: requests.Response) -> bool:
    """If FastAPI returns 401 (expired/invalid token), log out cleanly."""
    if response.status_code == 401:
        logout_user("Your session expired. Please log in again.")
        return True
    return False


def check_backend_health() -> dict | None:
    """Call GET /health on FastAPI to verify the backend server is running."""
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=3)
        if resp.ok:
            return resp.json()
    except requests.RequestException:
        pass
    return None


# ==============================================================================
# STEP 3: Login & Registration Gate (Shown Before Authentication)
# ==============================================================================
def render_auth_page() -> None:
    """Render Login and Register tabs. Users must sign in to unlock the chatbot."""
    st.title("🔐 Welcome to Multimodal Chatbot")
    st.caption("Please log in or create an account to access the chatbot.")

    # Show any session notice (e.g., after logout or token expiry)
    if "auth_notice" in st.session_state:
        st.info(st.session_state.pop("auth_notice"))

    # Quick backend health check so beginners know if FastAPI isn't started yet
    if not check_backend_health():
        st.error(
            f"Cannot reach FastAPI backend at `{BACKEND_URL}`.\n\n"
            "Start it in Terminal 1 with: `uvicorn backend.main:app --reload`"
        )

    login_tab, register_tab = st.tabs(["🔑 Login", "📝 Register"])

    # --- TAB 1: LOGIN ---
    with login_tab:
        with st.form("login_form"):
            identifier = st.text_input("Username or Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login", type="primary", use_container_width=True)

        if submitted:
            if not identifier.strip() or not password:
                st.warning("Please enter both your username/email and password.")
            else:
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/api/auth/login",
                        json={"identifier": identifier.strip(), "password": password},
                        timeout=15,
                    )
                    if resp.ok:
                        st.session_state["basic_auth"] = (identifier.strip(), password)
                        st.session_state["current_user"] = resp.json()
                        st.rerun()
                    else:
                        st.error(extract_error_message(resp))
                except requests.ConnectionError:
                    st.error(
                        f"Cannot reach FastAPI backend at `{BACKEND_URL}`. "
                        "Start it with: `uvicorn backend.main:app --reload`"
                    )
                except Exception as exc:
                    st.error(f"Login failed: {exc}")

    # --- TAB 2: REGISTER ---
    with register_tab:
        with st.form("register_form"):
            full_name = st.text_input("Full Name", placeholder="Example: Alex Morgan")
            username = st.text_input("Username", placeholder="Example: alexm")
            email = st.text_input("Email", placeholder="Example: alex@example.com")
            password = st.text_input("Password (min 6 characters)", type="password")
            confirm_password = st.text_input("Confirm Password", type="password")
            submitted = st.form_submit_button(
                "Create Account", type="primary", use_container_width=True
            )

        if submitted:
            if not all([full_name.strip(), username.strip(), email.strip(), password]):
                st.warning("Please fill in all fields.")
            elif len(password) < 6:
                st.warning("Password must be at least 6 characters long.")
            elif password != confirm_password:
                st.warning("Passwords do not match.")
            else:
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/api/auth/register",
                        json={
                            "full_name": full_name.strip(),
                            "username": username.strip(),
                            "email": email.strip(),
                            "password": password,
                        },
                        timeout=15,
                    )
                    if resp.status_code == 201:
                        st.success(
                            "Account created successfully! Switch to the **🔑 Login** tab to sign in."
                        )
                    else:
                        st.error(extract_error_message(resp))
                except requests.ConnectionError:
                    st.error(
                        f"Cannot reach FastAPI backend at `{BACKEND_URL}`. "
                        "Start it with: `uvicorn backend.main:app --reload`"
                    )
                except Exception as exc:
                    st.error(f"Registration failed: {exc}")


# ==============================================================================
# USE CASE 1: TEXT -> TEXT (Chatbot with Conversation Memory)
# ==============================================================================
def render_text_to_text(provider: str) -> None:
    """Send chat history as JSON to POST /api/text-to-text."""
    st.title("💬 Text → Text Chatbot")
    st.caption(f"Powered by FastAPI (`{provider.title()}` provider).")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if st.sidebar.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("Type your message here...")
    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Waiting for FastAPI backend..."):
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/api/text-to-text",
                        json={
                            "messages": st.session_state.messages,
                            "provider": provider,
                        },
                        auth=basic_auth_credentials(),
                        timeout=60,
                    )
                    if handle_unauthorized(resp):
                        return
                    if resp.ok:
                        reply = resp.json()["text"]
                        st.markdown(reply)
                        st.session_state.messages.append({"role": "assistant", "content": reply})
                    else:
                        st.error(f"Backend error: {extract_error_message(resp)}")
                except requests.ConnectionError:
                    st.error(
                        f"Cannot reach FastAPI backend at `{BACKEND_URL}`. "
                        "Start it with: `uvicorn backend.main:app --reload`"
                    )
                except Exception as exc:
                    st.error(f"Request failed: {exc}")


# ==============================================================================
# USE CASE 2: TEXT -> IMAGE (Generate an Image from Text)
# ==============================================================================
def render_text_to_image(provider: str) -> None:
    """Send a prompt as JSON to POST /api/text-to-image and display the PNG response."""
    st.title("🎨 Text → Image")
    st.caption("Describe an image and FastAPI will generate it for you.")

    if provider == "claude":
        st.info(
            "Note: Claude does not natively generate images. "
            "Switch Provider to Gemini for Text → Image."
        )

    prompt = st.text_area(
        "Enter your image description:",
        placeholder="Example: A cozy coffee shop on a rainy evening, watercolor painting style",
    )

    if st.button("Generate Image", type="primary"):
        if not prompt.strip():
            st.warning("Please enter an image description first.")
            return

        with st.spinner("Generating image via FastAPI..."):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/api/text-to-image",
                    json={"prompt": prompt, "provider": provider},
                    auth=basic_auth_credentials(),
                    timeout=90,
                )
                if handle_unauthorized(resp):
                    return
                if resp.ok:
                    image_bytes = resp.content
                    pil_image = Image.open(io.BytesIO(image_bytes))
                    st.image(pil_image, caption=prompt, use_container_width=True)
                    st.download_button(
                        label="⬇️ Download Image",
                        data=image_bytes,
                        file_name="generated_image.png",
                        mime=resp.headers.get("content-type", "image/png"),
                    )
                else:
                    st.error(f"Backend error: {extract_error_message(resp)}")
            except requests.ConnectionError:
                st.error(
                    f"Cannot reach FastAPI backend at `{BACKEND_URL}`. "
                    "Start it with: `uvicorn backend.main:app --reload`"
                )
            except Exception as exc:
                st.error(f"Request failed: {exc}")


# ==============================================================================
# USE CASE 3: IMAGE -> TEXT (Image Understanding / Vision)
# ==============================================================================
def render_image_to_text(provider: str) -> None:
    """Upload an image + question as multipart/form-data to POST /api/image-to-text."""
    st.title("🖼️ Image → Text")
    st.caption(f"Upload an image and ask `{provider.title()}` to describe or analyze it.")

    uploaded_image = st.file_uploader(
        "Upload an image",
        type=["png", "jpg", "jpeg", "webp"],
    )

    if uploaded_image is not None:
        pil_image = Image.open(uploaded_image)
        st.image(pil_image, caption="Uploaded Image", use_container_width=True)

    question = st.text_input(
        "What would you like to ask about this image?",
        value="Describe this image in detail.",
    )

    if st.button("Analyze Image", type="primary"):
        if uploaded_image is None:
            st.warning("Please upload an image first.")
            return

        with st.spinner("Analyzing image via FastAPI..."):
            try:
                files = {
                    "file": (
                        uploaded_image.name,
                        uploaded_image.getvalue(),
                        uploaded_image.type or "image/png",
                    )
                }
                data = {"question": question, "provider": provider}
                resp = requests.post(
                    f"{BACKEND_URL}/api/image-to-text",
                    files=files,
                    data=data,
                    auth=basic_auth_credentials(),
                    timeout=60,
                )
                if handle_unauthorized(resp):
                    return
                if resp.ok:
                    st.subheader("Response")
                    st.markdown(resp.json()["text"])
                else:
                    st.error(f"Backend error: {extract_error_message(resp)}")
            except requests.ConnectionError:
                st.error(
                    f"Cannot reach FastAPI backend at `{BACKEND_URL}`. "
                    "Start it with: `uvicorn backend.main:app --reload`"
                )
            except Exception as exc:
                st.error(f"Request failed: {exc}")


# ==============================================================================
# USE CASE 4: SPEECH -> TEXT (Audio Transcription & Voice Q&A)
# ==============================================================================
def render_speech_to_text(provider: str) -> None:
    """Upload recorded/selected audio as multipart/form-data to POST /api/speech-to-text."""
    st.title("🎤 Speech → Text")
    st.caption(f"Record your voice or upload audio for `{provider.title()}` to transcribe.")

    recorded_audio = st.audio_input("Record your voice")
    uploaded_audio = st.file_uploader(
        "Or upload an audio file",
        type=["wav", "mp3", "m4a", "ogg"],
    )

    audio_file = recorded_audio if recorded_audio is not None else uploaded_audio

    task = st.radio(
        "What should the AI do with the audio?",
        ["Transcribe only", "Transcribe and answer the spoken question"],
        horizontal=True,
    )

    if st.button("Process Speech", type="primary"):
        if audio_file is None:
            st.warning("Please record your voice or upload an audio file first.")
            return

        with st.spinner("Processing audio via FastAPI..."):
            try:
                files = {
                    "file": (
                        getattr(audio_file, "name", "recording.wav"),
                        audio_file.getvalue(),
                        audio_file.type or "audio/wav",
                    )
                }
                data = {"task": task, "provider": provider}
                resp = requests.post(
                    f"{BACKEND_URL}/api/speech-to-text",
                    files=files,
                    data=data,
                    auth=basic_auth_credentials(),
                    timeout=60,
                )
                if handle_unauthorized(resp):
                    return
                if resp.ok:
                    st.subheader("Result")
                    st.markdown(resp.json()["text"])
                else:
                    st.error(f"Backend error: {extract_error_message(resp)}")
            except requests.ConnectionError:
                st.error(
                    f"Cannot reach FastAPI backend at `{BACKEND_URL}`. "
                    "Start it with: `uvicorn backend.main:app --reload`"
                )
            except Exception as exc:
                st.error(f"Request failed: {exc}")


# ==============================================================================
# USE CASE 5: TEXT -> SPEECH (Convert Written Text into Spoken Audio)
# ==============================================================================
def render_text_to_speech(provider: str) -> None:
    """Send text + voice as JSON to POST /api/text-to-speech and play returned audio."""
    st.title("🔊 Text → Speech")
    st.caption(f"Type any text and FastAPI (`{provider.title()}`) will read it aloud.")

    text_to_speak = st.text_area(
        "Enter text to convert to speech:",
        value="Hello! Welcome to my multimodal chatbot powered by FastAPI and Streamlit.",
    )

    voice_name = "Kore"
    if provider == "gemini":
        voice_name = st.selectbox(
            "Choose a Gemini voice:",
            ["Kore", "Puck", "Charon", "Fenrir", "Aoede"],
        )
    else:
        st.caption("Using `gTTS` helper voice for Claude mode.")

    if st.button("Generate Speech", type="primary"):
        if not text_to_speak.strip():
            st.warning("Please enter some text first.")
            return

        with st.spinner("Generating speech via FastAPI..."):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/api/text-to-speech",
                    json={
                        "text": text_to_speak,
                        "voice": voice_name,
                        "provider": provider,
                    },
                    auth=basic_auth_credentials(),
                    timeout=60,
                )
                if handle_unauthorized(resp):
                    return
                if resp.ok:
                    audio_bytes = resp.content
                    content_type = resp.headers.get("content-type", "audio/wav")
                    ext = "mp3" if "mpeg" in content_type else "wav"

                    st.audio(audio_bytes, format=content_type)
                    st.download_button(
                        label=f"⬇️ Download Audio ({ext.upper()})",
                        data=audio_bytes,
                        file_name=f"speech.{ext}",
                        mime=content_type,
                    )
                else:
                    st.error(f"Backend error: {extract_error_message(resp)}")
            except requests.ConnectionError:
                st.error(
                    f"Cannot reach FastAPI backend at `{BACKEND_URL}`. "
                    "Start it with: `uvicorn backend.main:app --reload`"
                )
            except Exception as exc:
                st.error(f"Request failed: {exc}")


# ==============================================================================
# STEP 4: MAIN FUNCTION (Streamlit Entry Point with Auth Gate)
# ==============================================================================
def main() -> None:
    """Block unauthenticated users behind Login/Register; unlock chatbot after login."""
    st.set_page_config(
        page_title="Multimodal Chatbot (FastAPI + Streamlit)",
        page_icon="🤖",
        layout="centered",
    )

    # --- AUTH GATE: Require login before showing the chatbot ---
    if not st.session_state.get("basic_auth"):
        render_auth_page()
        return

    # --- AUTHENTICATED CHATBOT SIDEBAR ---
    user = st.session_state.get("current_user", {})
    st.sidebar.title("🤖 Multimodal Chatbot")
    st.sidebar.markdown(
        f"👤 **{user.get('full_name', 'User')}** (`@{user.get('username', '')}`)"
    )
    if st.sidebar.button("🚪 Logout", use_container_width=True):
        logout_user("You have been logged out.")

    st.sidebar.divider()

    # Provider dropdown (selects Gemini or Claude on the FastAPI backend)
    provider_label = st.sidebar.selectbox(
        "Choose AI Provider:",
        ["Gemini (Google)", "Claude (Anthropic)"],
    )
    provider = "claude" if "Claude" in provider_label else "gemini"

    # Use case navigation
    mode = st.sidebar.radio(
        "Choose a use case:",
        [
            "1. Text → Text (Chat)",
            "2. Text → Image",
            "3. Image → Text",
            "4. Speech → Text",
            "5. Text → Speech",
        ],
    )

    # Live FastAPI backend connection status in the sidebar
    st.sidebar.divider()
    health = check_backend_health()
    if health:
        st.sidebar.success("Backend Connected")
        models = health.get("models", {})
        if provider == "gemini":
            st.sidebar.caption(f"**Text / Vision / STT:** `{models.get('gemini_text')}`")
            st.sidebar.caption(f"**Text-to-Image:** `{models.get('gemini_image')}`")
            st.sidebar.caption(f"**Text-to-Speech:** `{models.get('gemini_tts')}`")
        else:
            st.sidebar.caption(f"**Claude Model:** `{models.get('claude')}`")
            if not health.get("claude_configured"):
                st.sidebar.warning("Add `ANTHROPIC_API_KEY` in `.env` to use Claude.")
    else:
        st.sidebar.error("Backend Offline")
        st.sidebar.caption("Run `uvicorn backend.main:app --reload` in a separate terminal.")

    # Route to the selected use case
    if mode == "1. Text → Text (Chat)":
        render_text_to_text(provider)
    elif mode == "2. Text → Image":
        render_text_to_image(provider)
    elif mode == "3. Image → Text":
        render_image_to_text(provider)
    elif mode == "4. Speech → Text":
        render_speech_to_text(provider)
    elif mode == "5. Text → Speech":
        render_text_to_speech(provider)


if __name__ == "__main__":
    main()
