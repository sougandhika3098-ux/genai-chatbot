# Beginner Multimodal Chatbot (FastAPI + SQLite Auth + Streamlit)

A beginner-friendly multimodal chatbot with **User Authorization (SQLite + PBKDF2 + JWT)** supporting **Google Gemini** and **Anthropic Claude** across 5 use cases:
1. **Text → Text**: Multi-turn chatbot with conversation memory.
2. **Text → Image**: Generate images from text prompts (Gemini).
3. **Image → Text**: Upload an image and ask questions about it.
4. **Speech → Text**: Record audio or upload a file to transcribe / answer it.
5. **Text → Speech**: Convert written text into spoken audio.

## Folder Structure

```text
genai_chatbot/
├── data/
│   └── users.db                    # [AUTO-CREATED] SQLite database storing users
├── backend/
│   ├── config.py                   # Loads .env (API keys, models, JWT & SQLite settings)
│   ├── database.py                 # SQLite connection helper + init_db() table creation
│   ├── schemas.py                  # Pydantic request & response models (Auth + Chatbot)
│   ├── services/
│   │   ├── auth_service.py         # PBKDF2 password hashing, JWT create/verify, Depends()
│   │   ├── gemini_service.py       # Google Gemini logic for all 5 use cases
│   │   └── claude_service.py       # Anthropic Claude logic + Speech helpers
│   ├── main.py                     # FastAPI app, CORS, /health, /api/auth/* & 5 protected /api/* routes
│   └── requirements.txt            # Backend-only dependencies (includes PyJWT)
├── frontend/
│   ├── app.py                      # Streamlit UI with Login/Register gate & Bearer token headers
│   └── requirements.txt            # Frontend-only dependencies
├── standalone/
│   └── app.py                      # Archived standalone Streamlit app (calls Gemini directly)
├── .env                            # Your API keys, JWT_SECRET_KEY, SQLITE_DB_PATH
├── .env.example                    # Template environment file
├── requirements.txt                # Installs both backend + frontend in one venv
└── README.md
```

## Setup (Single `venv`)

1. **Activate your virtual environment** (from `genai_chatbot/`):
   ```powershell
   cd genai_chatbot
   .\venv\Scripts\Activate.ps1
   ```

2. **Install all dependencies** (includes `PyJWT` for authentication):
   ```powershell
   pip install -r requirements.txt
   ```

3. **Check your `.env` file**:
   - Make sure `GOOGLE_API_KEY` is set.
   - Change `JWT_SECRET_KEY` to any long random string before deploying.
   - Optionally add `ANTHROPIC_API_KEY` if you want to use the Claude provider.

## How to Run (2 Terminals)

Open **two PowerShell terminals** inside `genai_chatbot/` with `(venv)` activated:

### Terminal 1 — Start the FastAPI Backend
```powershell
uvicorn backend.main:app --reload
```
- Automatically creates `genai_chatbot/data/users.db` and the `users` table on startup.
- Backend runs at: `http://127.0.0.1:8000`
- Swagger API Docs: `http://127.0.0.1:8000/docs`

### Terminal 2 — Start the Streamlit Frontend
```powershell
streamlit run frontend/app.py
```
- Frontend opens at: `http://localhost:8501`

## Using Register & Login

1. Open `http://localhost:8501` — you will see the **Login / Register** screen (all 5 chatbot modes stay locked until you sign in).
2. Open the **📝 Register** tab and create an account (Full Name, Username, Email, Password).
3. Switch to the **🔑 Login** tab and sign in using your **Username or Email** and Password.
4. Once logged in, your name appears in the sidebar along with a **🚪 Logout** button, and all 5 chatbot modes unlock!

## Testing Protected Endpoints in Swagger UI

1. Open `http://127.0.0.1:8000/docs`.
2. If you haven't registered yet, create an account via `POST /api/auth/register`.
3. Click the **Authorize** (`🔒`) button at the top-right of Swagger UI — you'll see **only Username and Password** fields. Enter your username (or email) and password and click **Authorize**.
4. You can now test `GET /api/auth/me` and all 5 `/api/*` chatbot endpoints directly from Swagger!
