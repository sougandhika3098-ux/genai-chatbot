"""
================================================================================
Anthropic Claude Service (`backend/services/claude_service.py`)
================================================================================
Implements all 5 multimodal use cases when Provider = "claude":
  - Text   -> Text   : Anthropic SDK (`client.messages.create`)
  - Text   -> Image  : Friendly notice (Claude does not natively generate images)
  - Image  -> Text   : Anthropic SDK Vision (base64 image + text prompt)
  - Speech -> Text   : `SpeechRecognition` helper for WAV audio (+ Claude Q&A)
  - Text   -> Speech : `gTTS` helper (returns MP3 audio bytes)
================================================================================
"""

import base64
import io

from backend.config import CLAUDE_MODEL, get_claude_client


# ------------------------------------------------------------------------------
# USE CASE 1: Text -> Text
# ------------------------------------------------------------------------------
def text_to_text(messages: list[dict], temperature: float = 0.7) -> str:
    """Send conversation history to Claude and return the assistant's text reply."""
    client = get_claude_client()

    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1024,
        temperature=temperature,
        messages=[{"role": m["role"], "content": m["content"]} for m in messages],
    )
    return response.content[0].text


# ------------------------------------------------------------------------------
# USE CASE 2: Text -> Image
# ------------------------------------------------------------------------------
def text_to_image(prompt: str, temperature: float = 1.0) -> tuple[bytes, str]:
    """Claude does not natively generate images; guide the user to switch to Gemini."""
    raise ValueError(
        "Claude does not support native Text → Image generation. "
        "Please select 'Gemini (Google)' in the sidebar Provider dropdown for image generation."
    )


# ------------------------------------------------------------------------------
# USE CASE 3: Image -> Text
# ------------------------------------------------------------------------------
def image_to_text(
    image_bytes: bytes,
    mime_type: str,
    question: str,
    temperature: float = 0.2,
) -> str:
    """Encode image bytes as base64 and send them to Claude Vision."""
    client = get_claude_client()
    image_b64 = base64.standard_b64encode(image_bytes).decode("utf-8")

    # Normalize jpg -> jpeg because Anthropic expects standard MIME types
    media_type = "image/jpeg" if mime_type == "image/jpg" else (mime_type or "image/png")

    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1024,
        temperature=temperature,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_b64,
                        },
                    },
                    {"type": "text", "text": question},
                ],
            }
        ],
    )
    return response.content[0].text


# ------------------------------------------------------------------------------
# USE CASE 4: Speech -> Text (SpeechRecognition Helper + optional Claude Q&A)
# ------------------------------------------------------------------------------
def speech_to_text(
    audio_bytes: bytes,
    mime_type: str,
    task: str = "Transcribe only",
    temperature: float = 0.0,
) -> str:
    """
    Transcribe WAV audio using the beginner-friendly `SpeechRecognition` library.
    If the user chose 'Transcribe and answer', send the transcript to Claude.
    """
    import speech_recognition as sr

    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio_data = recognizer.record(source)
        transcript = recognizer.recognize_google(audio_data)
    except Exception as exc:
        raise ValueError(
            f"Could not transcribe audio in Claude mode ({exc}). "
            "Tip: Record directly with the microphone or upload a .wav file, "
            "or switch Provider to Gemini for MP3/M4A/OGG support."
        ) from exc

    if task == "Transcribe only":
        return transcript

    # Use Claude to answer the transcribed question
    answer = text_to_text(
        messages=[{"role": "user", "content": transcript}],
        temperature=temperature,
    )
    return f"### Transcript\n{transcript}\n\n### Answer\n{answer}"


# ------------------------------------------------------------------------------
# USE CASE 5: Text -> Speech (gTTS Helper)
# ------------------------------------------------------------------------------
def text_to_speech(
    text: str,
    voice: str = "Kore",
    temperature: float = 0.7,
) -> tuple[bytes, str]:
    """Convert text into spoken MP3 audio using `gTTS` (Google Text-to-Speech)."""
    from gtts import gTTS

    buffer = io.BytesIO()
    tts = gTTS(text=text, lang="en")
    tts.write_to_fp(buffer)
    return buffer.getvalue(), "audio/mpeg"
