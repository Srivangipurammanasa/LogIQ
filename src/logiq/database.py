"""SQLite persistence layer for LogIQ analysis runs and alerts.

Uses Python's built-in ``sqlite3`` module in WAL mode with parameterized SQL
queries throughout. Supports configurable database paths via LogIQConfig,
safe deduplication on repeated saves, and explicit connection cleanup.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable

import pandas as pd

from logiq.config import load_config
from logiq.utils.time_utils import to_iso, utc_now_iso

VALID_STATUSES: tuple[str, ...] = ("Open", "Acknowledged", "Resolved")
VALID_SEVERITIES: tuple[str, ...] = ("Low", "Medium", "High", "Critical")

_SEVERITY_RANK = {
    "Low": 0,
    "Medium": 1,
    "High": 2,
    "Critical": 3,
}

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS analysis_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_name TEXT NOT NULL,
    log_format TEXT NOT NULL,
    total_logs INTEGER NOT NULL,
    anomaly_windows INTEGER NOT NULL,
    max_risk_score REAL NOT NULL,
    overall_severity TEXT NOT NULL,
    contamination REAL NOT NULL,
    window_minutes INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    source_name TEXT NOT NULL,
    window_start TEXT NOT NULL,
    window_end TEXT NOT NULL,
    risk_score REAL NOT NULL,
    severity TEXT NOT NULL,
    log_count INTEGER NOT NULL,
    error_count INTEGER NOT NULL,
    fatal_count INTEGER NOT NULL,
    reason TEXT NOT NULL,
    sample_message TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'Open' CHECK (status IN ('Open', 'Acknowledged', 'Resolved')),
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES analysis_runs(run_id) ON DELETE CASCADE,
    UNIQUE (source_name, window_start, window_end)
);

CREATE INDEX IF NOT EXISTS idx_alerts_severity_status ON alerts (severity, status);
CREATE INDEX IF NOT EXISTS idx_alerts_risk_score ON alerts (risk_score DESC);
CREATE INDEX IF NOT EXISTS idx_runs_created_at ON analysis_runs (created_at DESC);
"""


class DatabaseError(RuntimeError):
    """Raised when a SQLite operation fails inside LogIQ."""


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the SQLite file path from argument or project configuration."""
    if db_path is not None:
        path = Path(db_path).resolve()
    else:
        cfg = load_config()
        path = cfg.paths.db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a configured SQLite connection with WAL mode and foreign keys enabled."""
    path = resolve_db_path(db_path)
    try:
        conn = sqlite3.connect(str(path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to connect to SQLite database at '{path}': {exc}") from exc


def init_db(db_path: str | Path | None = None) -> Path:
    """Create tables and indexes if they do not exist; return the database path."""
    path = resolve_db_path(db_path)
    conn = _connect(path)
    try:
        with conn:
            conn.executescript(_SCHEMA_SQL)
        return path
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to initialize SQLite schema: {exc}") from exc
    finally:
        conn.close()


def get_journal_mode(db_path: str | Path | None = None) -> str:
    """Return the active SQLite journal mode (expected: ``'wal'``)."""
    conn = _connect(db_path)
    try:
        row = conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else ""
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to query SQLite journal mode: {exc}") from exc
    finally:
        conn.close()


def save_analysis_run(
    source_name: str,
    log_format: str,
    total_logs: int,
    anomaly_windows: int,
    max_risk_score: float,
    overall_severity: str,
    contamination: float,
    window_minutes: int,
    *,
    db_path: str | Path | None = None,
) -> int:
    """Persist metadata for a completed analysis run and return its ``run_id``."""
    init_db(db_path)
    sev = overall_severity if overall_severity in VALID_SEVERITIES else "Low"
    clamped_score = max(0.0, min(100.0, float(max_risk_score)))
    created_at = utc_now_iso()

    conn = _connect(db_path)
    try:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO analysis_runs (
                    source_name, log_format, total_logs, anomaly_windows,
                    max_risk_score, overall_severity, contamination,
                    window_minutes, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(source_name).strip() or "unknown",
                    str(log_format).strip() or "generic",
                    int(total_logs),
                    int(anomaly_windows),
                    round(clamped_score, 2),
                    sev,
                    float(contamination),
                    int(window_minutes),
                    created_at,
                ),
            )
            return int(cursor.lastrowid)
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to save analysis run: {exc}") from exc
    finally:
        conn.close()


def save_alerts(
    run_id: int,
    source_name: str,
    scored_windows: pd.DataFrame,
    *,
    min_severity: str = "Medium",
    db_path: str | Path | None = None,
) -> int:
    """Insert anomalous/elevated windows as alerts, skipping duplicates.

    Deduplication uses ``UNIQUE(source_name, window_start, window_end)`` so
    re-saving the same analysis batch does not flood the alerts table.
    Returns the number of newly inserted alert rows.
    """
    init_db(db_path)
    if scored_windows is None or scored_windows.empty:
        return 0
    if min_severity not in VALID_SEVERITIES:
        raise ValueError(f"Invalid min_severity {min_severity!r}. Choose from {VALID_SEVERITIES}.")

    min_rank = _SEVERITY_RANK[min_severity]
    created_at = utc_now_iso()
    clean_source = str(source_name).strip() or "unknown"

    rows_to_insert: list[tuple[object, ...]] = []
    for _, row in scored_windows.iterrows():
        is_anom = bool(row.get("is_anomaly", False))
        sev = str(row.get("severity", "Low"))
        if sev not in VALID_SEVERITIES:
            sev = "Low"
        if not is_anom and _SEVERITY_RANK[sev] < min_rank:
            continue

        risk_score = max(0.0, min(100.0, float(row.get("risk_score", 0.0))))
        rows_to_insert.append(
            (
                int(run_id),
                clean_source,
                to_iso(row.get("window_start")),
                to_iso(row.get("window_end")),
                round(risk_score, 2),
                sev,
                int(row.get("log_count", 0)),
                int(row.get("error_count", 0)),
                int(row.get("fatal_count", 0)),
                str(row.get("reason", "Statistical anomaly detected"))[:400],
                str(row.get("sample_message", ""))[:300],
                "Open",
                created_at,
            )
        )

    if not rows_to_insert:
        return 0

    conn = _connect(db_path)
    try:
        with conn:
            before_changes = conn.total_changes
            conn.executemany(
                """
                INSERT OR IGNORE INTO alerts (
                    run_id, source_name, window_start, window_end,
                    risk_score, severity, log_count, error_count,
                    fatal_count, reason, sample_message, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
            return int(conn.total_changes - before_changes)
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to save alerts for run_id={run_id}: {exc}") from exc
    finally:
        conn.close()


def fetch_runs(limit: int = 25, *, db_path: str | Path | None = None) -> pd.DataFrame:
    """Fetch recent analysis runs ordered newest first."""
    init_db(db_path)
    safe_limit = max(1, int(limit))
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT run_id, source_name, log_format, total_logs, anomaly_windows,
                   max_risk_score, overall_severity, contamination, window_minutes, created_at
            FROM analysis_runs
            ORDER BY run_id DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()
        return pd.DataFrame([dict(r) for r in rows])
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to fetch analysis runs: {exc}") from exc
    finally:
        conn.close()


def fetch_alerts(
    severities: Iterable[str] | None = None,
    statuses: Iterable[str] | None = None,
    run_id: int | None = None,
    *,
    db_path: str | Path | None = None,
) -> pd.DataFrame:
    """Fetch persisted alerts with optional parameterized severity, status, and run filters."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[object] = []

    if severities is not None:
        sev_list = [s for s in severities if s in VALID_SEVERITIES]
        if not sev_list:
            return pd.DataFrame()
        placeholders = ",".join("?" for _ in sev_list)
        clauses.append(f"severity IN ({placeholders})")
        params.extend(sev_list)

    if statuses is not None:
        st_list = [s for s in statuses if s in VALID_STATUSES]
        if not st_list:
            return pd.DataFrame()
        placeholders = ",".join("?" for _ in st_list)
        clauses.append(f"status IN ({placeholders})")
        params.extend(st_list)

    if run_id is not None:
        clauses.append("run_id = ?")
        params.append(int(run_id))

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT alert_id, run_id, source_name, window_start, window_end,
               risk_score, severity, log_count, error_count, fatal_count,
               reason, sample_message, status, created_at
        FROM alerts
        {where_sql}
        ORDER BY risk_score DESC, window_start DESC
    """

    conn = _connect(db_path)
    try:
        rows = conn.execute(query, params).fetchall()
        return pd.DataFrame([dict(r) for r in rows])
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to fetch alerts: {exc}") from exc
    finally:
        conn.close()


def update_alert_status(
    alert_id: int,
    new_status: str,
    *,
    db_path: str | Path | None = None,
) -> bool:
    """Update an alert's triage status (Open, Acknowledged, or Resolved)."""
    if new_status not in VALID_STATUSES:
        raise ValueError(f"Invalid status {new_status!r}. Allowed: {VALID_STATUSES}.")
    init_db(db_path)
    conn = _connect(db_path)
    try:
        with conn:
            cursor = conn.execute(
                "UPDATE alerts SET status = ? WHERE alert_id = ?",
                (new_status, int(alert_id)),
            )
            return cursor.rowcount > 0
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to update alert {alert_id}: {exc}") from exc
    finally:
        conn.close()


def delete_alert(alert_id: int, *, db_path: str | Path | None = None) -> bool:
    """Delete a single alert record by its ID. Returns True if a row was deleted."""
    init_db(db_path)
    conn = _connect(db_path)
    try:
        with conn:
            cursor = conn.execute(
                "DELETE FROM alerts WHERE alert_id = ?",
                (int(alert_id),),
            )
            return cursor.rowcount > 0
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to delete alert {alert_id}: {exc}") from exc
    finally:
        conn.close()


def clear_alerts(
    clear_runs: bool = False,
    *,
    db_path: str | Path | None = None,
) -> int:
    """Delete all alerts (and optionally analysis run history). Returns deleted alert count."""
    init_db(db_path)
    conn = _connect(db_path)
    try:
        with conn:
            cur = conn.execute("DELETE FROM alerts")
            deleted_count = int(cur.rowcount)
            if clear_runs:
                conn.execute("DELETE FROM analysis_runs")
            return deleted_count
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to clear alerts: {exc}") from exc
    finally:
        conn.close()

