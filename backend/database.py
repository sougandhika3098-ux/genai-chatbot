"""
================================================================================
SQLite Database Layer (`backend/database.py`)
================================================================================
Uses Python's built-in `sqlite3` module (no external database server needed).
Automatically creates `genai_chatbot/data/users.db` and the `users` table on
FastAPI startup.

Table `users`:
    - id            : INTEGER PRIMARY KEY AUTOINCREMENT
    - username      : TEXT UNIQUE NOT NULL       (lowercased login handle)
    - email         : TEXT UNIQUE NOT NULL       (lowercased email address)
    - full_name     : TEXT NOT NULL              (display name shown in sidebar)
    - password_hash : TEXT NOT NULL              (salted pbkdf2_sha256 salt$hash)
    - role          : TEXT NOT NULL DEFAULT 'user'
    - is_active     : INTEGER NOT NULL DEFAULT 1 (1 = active, 0 = disabled)
    - created_at    : TEXT NOT NULL              (UTC ISO-8601 timestamp)
================================================================================
"""

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from backend.config import SQLITE_DB_PATH


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection and return rows as dict-like `sqlite3.Row` objects."""
    target_path = Path(db_path) if db_path is not None else SQLITE_DB_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(target_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | None = None) -> None:
    """Create the `users` table if it does not already exist."""
    with closing(get_connection(db_path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                )
                """
            )


def create_user(
    username: str,
    email: str,
    full_name: str,
    password_hash: str,
    db_path: Path | None = None,
) -> dict:
    """Insert a new user row into SQLite and return the created user as a dict."""
    clean_username = username.strip().lower()
    clean_email = email.strip().lower()
    clean_full_name = full_name.strip()
    created_at = datetime.now(timezone.utc).isoformat()

    with closing(get_connection(db_path)) as conn:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO users (username, email, full_name, password_hash, role, is_active, created_at)
                VALUES (?, ?, ?, ?, 'user', 1, ?)
                """,
                (clean_username, clean_email, clean_full_name, password_hash, created_at),
            )
            user_id = cursor.lastrowid

    return get_user_by_id(user_id, db_path=db_path)


def get_user_by_username_or_email(
    identifier: str,
    db_path: Path | None = None,
) -> dict | None:
    """Look up a user by either username or email (case-insensitive)."""
    clean_id = identifier.strip().lower()
    with closing(get_connection(db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ? OR email = ? LIMIT 1",
            (clean_id, clean_id),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int, db_path: Path | None = None) -> dict | None:
    """Look up a single user by numeric primary key `id`."""
    with closing(get_connection(db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE id = ? LIMIT 1",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None
