"""Timestamp normalization and UTC formatting utilities."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
from dateutil import parser as dt_parser


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_timestamp(value: str | int | float | None) -> pd.Timestamp | None:
    """Safely parse heterogeneous log timestamps into naive UTC pandas Timestamps."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)):
        try:
            # Handle Unix epoch seconds or milliseconds
            ts = value / 1000.0 if value > 1e12 else float(value)
            return pd.Timestamp(ts, unit="s", tz="UTC").tz_convert(None)
        except Exception:
            return None

    text = str(value).strip()
    if not text:
        return None
    if text.isdigit():
        num = int(text)
        try:
            ts = num / 1000.0 if num > 1e12 else float(num)
            return pd.Timestamp(ts, unit="s", tz="UTC").tz_convert(None)
        except Exception:
            return None
    try:
        dt = dt_parser.parse(text, fuzzy=True)
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return pd.Timestamp(dt)
    except Exception:
        return None


def to_iso(ts: pd.Timestamp | datetime | None) -> str:
    if ts is None or pd.isna(ts):
        return utc_now_iso()
    return pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M:%S")

