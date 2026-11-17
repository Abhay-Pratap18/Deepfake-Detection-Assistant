"""
Database Operations — Deepfake Detection Assistant
Uses SQLite for persistent storage of multi-modal analysis history and analytics telemetry.
"""
from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent / "detections.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id          TEXT PRIMARY KEY,
    type        TEXT NOT NULL CHECK(type IN ('text', 'video', 'image')),
    input_name  TEXT NOT NULL,
    prediction  TEXT,
    score       REAL,
    model_ready INTEGER NOT NULL DEFAULT 0,
    details     TEXT,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_analyses_type ON analyses(type);
CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses(created_at);
"""


def _get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_db() -> None:
    """Initialize database tables and indexes."""
    with _get_connection() as conn:
        conn.executescript(SCHEMA)


