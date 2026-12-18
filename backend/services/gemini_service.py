"""
================================================================================
Google Gemini Service (`backend/services/gemini_service.py`)
================================================================================
Contains all 5 multimodal use cases powered by the official `google-genai` SDK.
Each function has its own beginner-friendly default `temperature`:
  - Text   -> Text   : 0.7 (balanced creativity)
  - Text   -> Image  : 1.0 (creative artwork)
  - Image  -> Text   : 0.2 (accurate, factual vision)
  - Speech -> Text   : 0.0 (deterministic transcription)
  - Text   -> Speech : 0.7 (natural, expressive voice)
================================================================================
"""

import io
import wave
from PIL import Image
from google.genai import types

from backend.config import (
    GEMINI_IMAGE_MODEL,
    GEMINI_TEXT_MODEL,
    GEMINI_TTS_MODEL,
    get_gemini_client,
)


def _pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 24000) -> bytes:
    """Wrap raw 16-bit mono PCM audio bytes into a playable WAV container."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)          # Mono
        wav_file.setsampwidth(2)          # 16-bit audio (2 bytes)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_bytes)
    return buffer.getvalue()


# ------------------------------------------------------------------------------
# USE CASE 1: Text -> Text
# ------------------------------------------------------------------------------
def text_to_text(messages: list[dict], temperature: float = 0.7) -> str:
    """Send conversation history to Gemini and return the assistant's text reply."""
    client = get_gemini_client()

    # Gemini calls the assistant role "model"
    gemini_history = [
        types.Content(
            role="model" if msg["role"] == "assistant" else "user",
            parts=[types.Part.from_text(text=msg["content"])],
        )
        for msg in messages
    ]

    response = client.models.generate_content(
        model=GEMINI_TEXT_MODEL,
        contents=gemini_history,
        config=types.GenerateContentConfig(temperature=temperature),
    )
    return response.text or "(No text returned)"


# ------------------------------------------------------------------------------
# USE CASE 2: Text -> Image
# ------------------------------------------------------------------------------
def text_to_image(prompt: str, temperature: float = 1.0) -> tuple[bytes, str]:
    """Generate an image from a text prompt and return `(image_bytes, mime_type)`."""
    client = get_gemini_client()

    response = client.models.generate_content(
        model=GEMINI_IMAGE_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["TEXT", "IMAGE"],
            temperature=temperature,
        ),
    )

    for part in response.candidates[0].content.parts:
        if part.inline_data is not None:
            mime_type = part.inline_data.mime_type or "image/png"
            return part.inline_data.data, mime_type

    raise ValueError("Gemini did not return an image. Try rephrasing your prompt.")


# ------------------------------------------------------------------------------
# USE CASE 3: Image -> Text
# ------------------------------------------------------------------------------
def image_to_text(image_bytes: bytes, question: str, temperature: float = 0.2) -> str:
    """Open uploaded image bytes with Pillow and ask Gemini to analyze the image."""
    client = get_gemini_client()
    pil_image = Image.open(io.BytesIO(image_bytes))

    response = client.models.generate_content(
        model=GEMINI_TEXT_MODEL,
        contents=[pil_image, question],
        config=types.GenerateContentConfig(temperature=temperature),
    )
    return response.text or "(No text returned)"


# ------------------------------------------------------------------------------
# USE CASE 4: Speech -> Text
# ------------------------------------------------------------------------------
def speech_to_text(
    audio_bytes: bytes,
    mime_type: str,
    task: str = "Transcribe only",
    temperature: float = 0.0,
) -> str:
    """Transcribe uploaded/recorded audio (and optionally answer the spoken question)."""
    client = get_gemini_client()

    if task == "Transcribe only":
        instruction = "Transcribe this audio accurately into text."
    else:
        instruction = (
            "First write the exact transcript of the audio under a 'Transcript' heading, "
            "then answer the speaker's question under an 'Answer' heading."
        )

    audio_part = types.Part.from_bytes(
        data=audio_bytes,
        mime_type=mime_type or "audio/wav",
    )

    response = client.models.generate_content(
        model=GEMINI_TEXT_MODEL,
        contents=[audio_part, instruction],
        config=types.GenerateContentConfig(temperature=temperature),
    )
    return response.text or "(No text returned)"


# ------------------------------------------------------------------------------
# USE CASE 5: Text -> Speech
# ------------------------------------------------------------------------------
def text_to_speech(
    text: str,
    voice: str = "Kore",
    temperature: float = 0.7,
) -> tuple[bytes, str]:
    """Convert text into spoken WAV audio using Gemini TTS and return `(wav_bytes, mime_type)`."""
    client = get_gemini_client()

    response = client.models.generate_content(
        model=GEMINI_TTS_MODEL,
        contents=f"Read the following text clearly:\n\n{text}",
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            temperature=temperature,
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                )
            ),
        ),
    )

    raw_audio = response.candidates[0].content.parts[0].inline_data.data

    # Gemini 3.8 TTS returns a complete WAV file (starts with b"RIFF").
    # If an older model returns raw PCM bytes instead, wrap it in WAV.
    wav_bytes = raw_audio if raw_audio.startswith(b"RIFF") else _pcm_to_wav(raw_audio)
    return wav_bytes, "audio/wav"
