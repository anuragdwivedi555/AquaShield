from __future__ import annotations

import os
from typing import Any
from uuid import uuid4

from src.alert_system import Alert

MODEL_ARTIFACT = "models/aquashield_efficientnet.h5"


def _require_psycopg():
    try:
        import psycopg
        from psycopg.rows import dict_row
        from psycopg.types.json import Jsonb
    except Exception as exc:
        raise RuntimeError(
            "psycopg is not installed. Install the project requirements to enable Neon PostgreSQL."
        ) from exc
    return psycopg, dict_row, Jsonb


def get_database_url() -> str | None:
    return os.getenv("DATABASE_URL") or os.getenv("NEON_DATABASE_URL")


def is_database_configured() -> bool:
    return bool(get_database_url())


def _connect():
    database_url = get_database_url()
    if not database_url:
        raise RuntimeError("DATABASE_URL is not set.")

    psycopg, dict_row, _ = _require_psycopg()
    return psycopg.connect(database_url, row_factory=dict_row)


def init_database() -> None:
    """Create the canonical AquaShield tables if they do not already exist."""
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis_records (
                    id UUID PRIMARY KEY,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    image_sha256 TEXT NOT NULL,
                    uploaded_filename TEXT,
                    uploaded_mime_type TEXT,
                    uploaded_image BYTEA NOT NULL,
                    location TEXT NOT NULL,
                    label TEXT NOT NULL,
                    confidence DOUBLE PRECISION NOT NULL,
                    severity TEXT NOT NULL,
                    is_polluted BOOLEAN NOT NULL,
                    all_probs JSONB NOT NULL,
                    gemma_enabled BOOLEAN NOT NULL,
                    report_source TEXT NOT NULL,
                    analysis_report TEXT NOT NULL,
                    gemma_model_id TEXT,
                    model_artifact TEXT NOT NULL,
                    image_size_bytes INTEGER NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS analysis_alerts (
                    id UUID PRIMARY KEY,
                    analysis_id UUID NOT NULL UNIQUE REFERENCES analysis_records(id) ON DELETE CASCADE,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    level TEXT NOT NULL,
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    actions JSONB NOT NULL,
                    color TEXT NOT NULL,
                    icon TEXT NOT NULL,
                    location TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_analysis_records_created_at
                ON analysis_records (created_at DESC)
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_analysis_records_label
                ON analysis_records (label)
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_analysis_alerts_level
                ON analysis_alerts (level)
                """
            )
        conn.commit()


def save_analysis_record(
    *,
    image_sha256: str,
    image_bytes: bytes,
    uploaded_filename: str | None,
    uploaded_mime_type: str | None,
    location: str,
    prediction: dict[str, Any],
    alert: Alert,
    report: str,
    gemma_enabled: bool,
    report_source: str,
    gemma_model_id: str | None = None,
) -> str:
    """Persist a full analysis record and its alert to Neon PostgreSQL."""
    _, _, Jsonb = _require_psycopg()

    analysis_id = str(uuid4())
    alert_id = str(uuid4())

    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO analysis_records (
                    id,
                    image_sha256,
                    uploaded_filename,
                    uploaded_mime_type,
                    uploaded_image,
                    location,
                    label,
                    confidence,
                    severity,
                    is_polluted,
                    all_probs,
                    gemma_enabled,
                    report_source,
                    analysis_report,
                    gemma_model_id,
                    model_artifact,
                    image_size_bytes
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                """,
                (
                    analysis_id,
                    image_sha256,
                    uploaded_filename,
                    uploaded_mime_type,
                    image_bytes,
                    location,
                    prediction["label"],
                    prediction["confidence"],
                    prediction["severity"],
                    prediction["is_polluted"],
                    Jsonb(prediction["all_probs"]),
                    gemma_enabled,
                    report_source,
                    report,
                    gemma_model_id,
                    MODEL_ARTIFACT,
                    len(image_bytes),
                ),
            )
            cur.execute(
                """
                INSERT INTO analysis_alerts (
                    id,
                    analysis_id,
                    level,
                    title,
                    message,
                    actions,
                    color,
                    icon,
                    location
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    alert_id,
                    analysis_id,
                    alert.level,
                    alert.title,
                    alert.message,
                    Jsonb(alert.actions),
                    alert.color,
                    alert.icon,
                    location,
                ),
            )
        conn.commit()

    return analysis_id


def list_recent_analysis_records(limit: int = 10) -> list[dict[str, Any]]:
    """Fetch recent analysis records for the dashboard."""
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    records.id,
                    records.created_at,
                    records.location,
                    records.uploaded_filename,
                    records.label,
                    records.confidence,
                    records.severity,
                    records.report_source,
                    records.gemma_enabled,
                    alerts.level AS alert_level,
                    alerts.title AS alert_title
                FROM analysis_records AS records
                LEFT JOIN analysis_alerts AS alerts
                  ON alerts.analysis_id = records.id
                ORDER BY records.created_at DESC
                LIMIT %s
                """,
                (limit,),
            )
            rows = cur.fetchall()
    return list(rows)
