"""
================================================================================
Beginner Multimodal Chatbot with Streamlit + Google GenAI (Gemini)
================================================================================
This beginner-friendly app demonstrates 5 core Generative AI use cases using a
single Google API key stored safely in a `.env` file:

    1. Text   -> Text   : A normal chatbot that remembers your conversation.
    2. Text   -> Image  : Type a description and generate a brand-new image.
    3. Image  -> Text   : Upload an image and ask Gemini to describe/analyze it.
    4. Speech -> Text   : Record or upload audio and transcribe/answer it.
    5. Text   -> Speech : Type text and let Gemini read it aloud as audio.

Code Structure:
    - Each use case is written in its own clean Python function.
    - `main()` at the bottom ties everything together: loads `.env`, creates
      the Google client, draws the sidebar menu, and calls the selected function.

How to Run:
    1. pip install -r requirements.txt
    2. Add your GOOGLE_API_KEY inside genai_chatbot/.env
    3. streamlit run app.py
================================================================================
"""

# ==============================================================================
# STEP 1: Import Required Libraries
# ==============================================================================
# Built-in Python libraries (no pip install needed):
import io                          # Treats raw bytes in memory like a file (for images & audio)
import os                          # Reads environment variables (such as GOOGLE_API_KEY)
from pathlib import Path          # Builds file paths cleanly on Windows, Mac, and Linux
import wave                        # Converts raw audio bytes into a standard .wav audio file

# Third-party libraries (installed from requirements.txt):
import streamlit as st             # Creates the interactive web interface
from dotenv import load_dotenv     # Loads variables from the .env file into os.environ
from PIL import Image              # Pillow library: opens and handles images cleanly
from google import genai           # Official Google GenAI SDK for Gemini models
from google.genai import types     # Data structures for configs, chat messages, and audio/image parts


# ==============================================================================
# STEP 2: Helper Functions (Config, Google Client, and Audio Conversion)
# ==============================================================================
def load_config() -> dict:
    """
    Load the API key and model names from `genai_chatbot/.env`.
    Using `.env` keeps your secret API key out of your Python source code.
    """
    # Look for .env in genai_chatbot/ (parent of standalone/)
    env_path = Path(__file__).resolve().parents[1] / ".env"
    load_dotenv(dotenv_path=env_path, override=True)

    return {
        "api_key": os.getenv("GOOGLE_API_KEY"),
        "text_model": os.getenv("GEMINI_TEXT_MODEL", "gemini-3.5-flash-lite"),
        "image_model": os.getenv("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image"),
        "tts_model": os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts"),
    }


@st.cache_resource
def get_client(api_key: str) -> genai.Client:
    """
    Create and reuse a single Google GenAI client across Streamlit reruns.
    `@st.cache_resource` prevents reconnecting to the API on every button click.
    We set `api_version="v1beta"` because TTS (`speech_config`) requires v1beta.
    """
    return genai.Client(
        api_key=api_key,
        http_options={"api_version": "v1beta"},
    )


def pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 24000) -> bytes:
    """
    Wrap raw 16-bit mono PCM audio bytes (returned by Gemini TTS) into a
    standard WAV file in memory so web browsers can play it with `st.audio()`.
    """
    buffer = io.BytesIO()                 # Create an in-memory file buffer
    with wave.open(buffer, "wb") as wav:  # Open buffer for writing WAV data
        wav.setnchannels(1)               # 1 channel = Mono
        wav.setsampwidth(2)               # 2 bytes per sample = 16-bit audio
        wav.setframerate(sample_rate)     # 24,000 Hz (Gemini TTS default)
        wav.writeframes(pcm_bytes)        # Write the actual sound data
    return buffer.getvalue()              # Return the finished WAV file as bytes


# ==============================================================================
# USE CASE 1: TEXT -> TEXT (Chatbot with Conversation Memory)
# ==============================================================================
def render_text_to_text(client: genai.Client, model: str, temperature: float = 0.7) -> None:
    """
    1. Store past messages in `st.session_state.messages` so they survive reruns.
    2. Display all previous messages as chat bubbles (`st.chat_message`).
    3. Send the full conversation history to Gemini with the chosen `temperature`
       and display + save its reply.
    """
    st.title("💬 Text → Text Chatbot")
    st.caption("Ask anything! The chatbot remembers earlier messages in this session.")

    # Initialize chat history the very first time the app loads
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Optional sidebar button to reset the conversation
    if st.sidebar.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    # Re-draw all previous messages on every Streamlit rerun
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):  # "user" or "assistant"
            st.markdown(msg["content"])

    # Show the chat input box at the bottom of the screen
    user_prompt = st.chat_input("Type your message here...")

    if user_prompt:
        # Save and immediately show the user's message
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        # Convert chat history into Gemini's Content format
        # Note: Streamlit uses "assistant", while Gemini uses "model".
        gemini_history = [
            types.Content(
                role="model" if m["role"] == "assistant" else "user",
                parts=[types.Part.from_text(text=m["content"])],
            )
            for m in st.session_state.messages
        ]

        # Call Gemini with the chosen temperature and display the assistant's reply
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = client.models.generate_content(
                        model=model,
                        contents=gemini_history,
                        config=types.GenerateContentConfig(
                            temperature=temperature,  # Controls randomness (0 = factual, higher = creative)
                        ),
                    )
                    reply = response.text or "(No text returned)"
                    st.markdown(reply)
                    st.session_state.messages.append({"role": "assistant", "content": reply})
                except Exception as e:
                    st.error(f"Error generating response: {e}")


# ==============================================================================
# USE CASE 2: TEXT -> IMAGE (Generate an Image from Text)
# ==============================================================================
def render_text_to_image(client: genai.Client, model: str, temperature: float = 1.0) -> None:
    """
    1. Take a text description from the user (`st.text_area`).
    2. Ask Gemini for an IMAGE output via `response_modalities=["TEXT", "IMAGE"]`.
    3. Open the returned bytes with Pillow (`Image.open`), display, and download.
    """
    st.title("🎨 Text → Image")
    st.caption("Describe an image and Gemini will generate it for you.")

    prompt = st.text_area(
        "Enter your image description:",
        placeholder="Example: A cozy coffee shop on a rainy evening, watercolor painting style",
    )

    if st.button("Generate Image", type="primary"):
        if not prompt.strip():
            st.warning("Please enter an image description first.")
            return

        with st.spinner("Generating image..."):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_modalities=["TEXT", "IMAGE"],
                        temperature=temperature,
                    ),
                )

                image_found = False
                for part in response.candidates[0].content.parts:
                    if part.inline_data is not None:
                        image_bytes = part.inline_data.data
                        pil_image = Image.open(io.BytesIO(image_bytes))

                        st.image(pil_image, caption=prompt, use_container_width=True)
                        st.download_button(
                            label="⬇️ Download Image",
                            data=image_bytes,
                            file_name="generated_image.png",
                            mime=part.inline_data.mime_type or "image/png",
                        )
                        image_found = True
                    elif part.text:
                        st.write(part.text)

                if not image_found:
                    st.warning("No image was returned. Try rephrasing your prompt.")
            except Exception as e:
                st.error(f"Error generating image: {e}")


# ==============================================================================
# USE CASE 3: IMAGE -> TEXT (Image Understanding / Vision)
# ==============================================================================
def render_image_to_text(client: genai.Client, model: str, temperature: float = 0.2) -> None:
    """
    1. Upload an image using `st.file_uploader` and open it with Pillow.
    2. Pass BOTH the Pillow image and the user's question `[pil_image, question]`
       to `client.models.generate_content(...)`.
    3. Display Gemini's text explanation.
    """
    st.title("🖼️ Image → Text")
    st.caption("Upload an image and ask Gemini to describe or analyze it.")

    uploaded_image = st.file_uploader(
        "Upload an image",
        type=["png", "jpg", "jpeg", "webp"],
    )

    pil_image = None
    if uploaded_image is not None:
        pil_image = Image.open(uploaded_image)
        st.image(pil_image, caption="Uploaded Image", use_container_width=True)

    question = st.text_input(
        "What would you like to ask about this image?",
        value="Describe this image in detail.",
    )

    if st.button("Analyze Image", type="primary"):
        if pil_image is None:
            st.warning("Please upload an image first.")
            return

        with st.spinner("Analyzing image..."):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=[pil_image, question],
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                    ),
                )
                st.subheader("Response")
                st.markdown(response.text)
            except Exception as e:
                st.error(f"Error analyzing image: {e}")


# ==============================================================================
# USE CASE 4: SPEECH -> TEXT (Audio Transcription & Voice Q&A)
# ==============================================================================
def render_speech_to_text(client: genai.Client, model: str, temperature: float = 0.0) -> None:
    """
    1. Record voice with `st.audio_input` OR upload an audio file.
    2. Wrap the audio bytes in `types.Part.from_bytes(data=..., mime_type=...)`.
    3. Send `[audio_part, instruction]` to Gemini and display the transcript/answer.
    """
    st.title("🎤 Speech → Text")
    st.caption("Record your voice or upload an audio file for Gemini to transcribe.")

    recorded_audio = st.audio_input("Record your voice")
    uploaded_audio = st.file_uploader(
        "Or upload an audio file",
        type=["wav", "mp3", "m4a", "ogg"],
    )

    # Use whichever audio input the user provided (microphone takes priority)
    audio_file = recorded_audio if recorded_audio is not None else uploaded_audio

    task = st.radio(
        "What should Gemini do with the audio?",
        ["Transcribe only", "Transcribe and answer the spoken question"],
        horizontal=True,
    )

    if st.button("Process Speech", type="primary"):
        if audio_file is None:
            st.warning("Please record your voice or upload an audio file first.")
            return

        if task == "Transcribe only":
            instruction = "Transcribe this audio accurately into text."
        else:
            instruction = (
                "First write the exact transcript of the audio under a 'Transcript' heading, "
                "then answer the speaker's question under an 'Answer' heading."
            )

        with st.spinner("Listening and transcribing..."):
            try:
                audio_part = types.Part.from_bytes(
                    data=audio_file.getvalue(),
                    mime_type=audio_file.type or "audio/wav",
                )

                response = client.models.generate_content(
                    model=model,
                    contents=[audio_part, instruction],
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                    ),
                )
                st.subheader("Result")
                st.markdown(response.text)
            except Exception as e:
                st.error(f"Error processing audio: {e}")


# ==============================================================================
# USE CASE 5: TEXT -> SPEECH (Convert Written Text into Spoken Audio)
# ==============================================================================
def render_text_to_speech(client: genai.Client, model: str, temperature: float = 0.7) -> None:
    """
    1. Take text and a chosen voice from the user.
    2. Call Gemini TTS with `response_modalities=["AUDIO"]` and `SpeechConfig`.
    3. Convert raw PCM bytes to WAV via `pcm_to_wav()` and play with `st.audio()`.
    """
    st.title("🔊 Text → Speech")
    st.caption("Type any text and Gemini will read it aloud.")

    text_to_speak = st.text_area(
        "Enter text to convert to speech:",
        value="Hello! Welcome to my beginner multimodal chatbot powered by Google Gemini.",
    )

    voice_name = st.selectbox(
        "Choose a voice:",
        ["Kore", "Puck", "Charon", "Fenrir", "Aoede"],
    )

    if st.button("Generate Speech", type="primary"):
        if not text_to_speak.strip():
            st.warning("Please enter some text first.")
            return

        with st.spinner("Generating audio..."):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=f"Read the following text clearly:\n\n{text_to_speak}",
                    config=types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        temperature=temperature,
                        speech_config=types.SpeechConfig(
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                    voice_name=voice_name
                                )
                            )
                        ),
                    ),
                )

                # Extract the audio bytes returned by Gemini TTS
                audio_part = response.candidates[0].content.parts[0]
                raw_audio = audio_part.inline_data.data

                # Gemini 3.8 TTS returns a complete WAV file (starts with b"RIFF").
                # If an older model returns raw PCM bytes instead, wrap it in WAV.
                if raw_audio.startswith(b"RIFF"):
                    wav_bytes = raw_audio
                else:
                    wav_bytes = pcm_to_wav(raw_audio)

                st.audio(wav_bytes, format="audio/wav")
                st.download_button(
                    label="⬇️ Download Audio (WAV)",
                    data=wav_bytes,
                    file_name="speech.wav",
                    mime="audio/wav",
                )
            except Exception as e:
                st.error(f"Error generating speech: {e}")


# ==============================================================================
# STEP 3: MAIN FUNCTION (Application Entry Point)
# ==============================================================================
def main() -> None:
    """
    Main entry point of the Streamlit app:
      1. Configure the page title and icon.
      2. Load API key & model names from `.env`.
      3. Create the cached Google GenAI client.
      4. Render the sidebar menu and call the selected use-case function.
    """
    st.set_page_config(
        page_title="Gemini Multimodal Chatbot",
        page_icon="🤖",
        layout="wide",
    )

    # Load .env configuration
    config = load_config()
    api_key = config["api_key"]

    # Stop early with a clear message if GOOGLE_API_KEY is missing
    if not api_key or api_key == "your_google_api_key_here":
        st.error(
            "**GOOGLE_API_KEY is missing!**\n\n"
            "1. Create a `.env` file inside the `genai_chatbot` folder.\n"
            "2. Add `GOOGLE_API_KEY=your_key` from https://aistudio.google.com/apikey.\n"
            "3. Refresh this page."
        )
        st.stop()

    # Initialize the reusable Google GenAI client
    client = get_client(api_key)

    # Sidebar navigation to pick one of the 5 use cases
    st.sidebar.title("🤖 Multimodal Chatbot")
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

    # Show active models in the sidebar
    st.sidebar.divider()
    st.sidebar.caption(f"**Text / Vision / Speech-to-Text:** `{config['text_model']}`")
    st.sidebar.caption(f"**Text-to-Image:** `{config['image_model']}`")
    st.sidebar.caption(f"**Text-to-Speech:** `{config['tts_model']}`")

    # Route to the chosen use-case function (each has its own default temperature)
    if mode == "1. Text → Text (Chat)":
        render_text_to_text(client, config["text_model"])
    elif mode == "2. Text → Image":
        render_text_to_image(client, config["image_model"])
    elif mode == "3. Image → Text":
        render_image_to_text(client, config["text_model"])
    elif mode == "4. Speech → Text":
        render_speech_to_text(client, config["text_model"])
    elif mode == "5. Text → Speech":
        render_text_to_speech(client, config["tts_model"])


# Standard Python entry point: runs main() when Streamlit executes this file
if __name__ == "__main__":
    main()
