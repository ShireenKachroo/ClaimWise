"""SQLite persistence for policies, conversations and messages."""

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from claimwise.config import get_database_path


_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    pages INTEGER NOT NULL,
    chunks INTEGER NOT NULL,
    size_bytes INTEGER NOT NULL,
    warnings INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id),
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL
        REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    topic TEXT,
    payload TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation
    ON messages (conversation_id, id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Open a short-lived connection per operation, safe across threads."""

    def __init__(self, path: str | None = None) -> None:
        self.path = path or get_database_path()
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
        finally:
            connection.close()

    def _rows(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self._connect() as connection:
            return [dict(row) for row in connection.execute(sql, params)]

    def _execute(self, sql: str, params: tuple = ()) -> int:
        with self._connect() as connection:
            return connection.execute(sql, params).lastrowid

    # Policies
    def save_document(
        self,
        document_id: str,
        filename: str,
        *,
        pages: int,
        chunks: int,
        size_bytes: int,
        warnings: int = 0,
    ) -> None:
        self._execute(
            "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET pages=excluded.pages, "
            "chunks=excluded.chunks, warnings=excluded.warnings",
            (document_id, filename, pages, chunks, size_bytes, warnings, _now()),
        )

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        rows = self._rows("SELECT * FROM documents WHERE id = ?", (document_id,))
        return rows[0] if rows else None

    def list_documents(self) -> list[dict[str, Any]]:
        return self._rows("SELECT * FROM documents ORDER BY created_at DESC")

    # Conversations
    def create_conversation(self, document_id: str, title: str) -> str:
        conversation_id = uuid.uuid4().hex
        now = _now()
        self._execute(
            "INSERT INTO conversations VALUES (?, ?, ?, ?, ?)",
            (conversation_id, document_id, title.strip()[:80] or "New chat", now, now),
        )
        return conversation_id

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        rows = self._rows(
            "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
        )
        return rows[0] if rows else None

    def list_conversations(self) -> list[dict[str, Any]]:
        return self._rows("SELECT * FROM conversations ORDER BY updated_at DESC")

    def rename_conversation(self, conversation_id: str, title: str) -> bool:
        title = title.strip()[:80]
        if not title:
            return False
        self._execute(
            "UPDATE conversations SET title = ? WHERE id = ?",
            (title, conversation_id),
        )
        return True

    def delete_conversation(self, conversation_id: str) -> None:
        """Delete a chat and its messages. The policy is left untouched."""
        self._execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    # Messages
    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        topic: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> int:
        now = _now()
        with self._connect() as connection:
            message_id = connection.execute(
                "INSERT INTO messages "
                "(conversation_id, role, content, topic, payload, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (conversation_id, role, content, topic, json.dumps(payload or {}), now),
            ).lastrowid
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
        return message_id

    def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        rows = self._rows(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        )
        for row in rows:
            row["payload"] = json.loads(row["payload"])
        return rows

    def delete_message(self, message_id: int) -> None:
        self._execute("DELETE FROM messages WHERE id = ?", (message_id,))