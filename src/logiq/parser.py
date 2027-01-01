"""Log parsing, normalization, and severity categorization for LogIQ.

Supports:
- LogIQ canonical pipe format: ``YYYY-MM-DD HH:MM:SS | LEVEL | service | message``
- Loghub Blue Gene/L (BGL) format
- Flexible generic timestamped and syslog-style lines

All valid entries are normalized into a consistent pandas DataFrame schema and
categorized into INFO, WARNING, ERROR, or FATAL.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Literal

import pandas as pd

from logiq.config import LogIQConfig, load_config
from logiq.utils.time_utils import parse_timestamp

LogFormat = Literal["auto", "pipe", "bgl", "generic"]

CANONICAL_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "level",
    "service",
    "message",
    "template",
    "has_critical_keyword",
    "is_bgl_alert",
    "raw_line",
)

SUPPORTED_EXTENSIONS = {".log", ".txt"}

# Format-specific compiled regexes.
_PIPE_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?)\s*\|\s*"
    r"(?P<level>[A-Za-z]+)\s*\|\s*"
    r"(?P<service>[^|]+?)\s*\|\s*"
    r"(?P<message>.*)$"
)

_BGL_RE = re.compile(
    r"^(?P<alert>\S+)\s+"
    r"(?P<epoch>\d+)\s+"
    r"(?P<date>\d{4}\.\d{2}\.\d{2})\s+"
    r"(?P<node1>\S+)\s+"
    r"(?P<dt>\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d+)\s+"
    r"(?P<node2>\S+)\s+"
    r"(?P<type>\S+)\s+"
    r"(?P<component>\S+)\s+"
    r"(?P<level>[A-Za-z]+)\s+"
    r"(?P<message>.*)$"
)

_GENERIC_TS_RE = re.compile(
    r"^(?P<ts>\d{4}[-/]\d{2}[-/]\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?)\s+"
    r"(?:\[?(?P<level>TRACE|DEBUG|INFO|NOTICE|WARN|WARNING|ERR|ERROR|CRIT|CRITICAL|FATAL|PANIC|EMERG|SEVERE)\]?\s+)?"
    r"(?:(?P<service>[A-Za-z0-9_.\-/]+(?:\[\d+\])?):?\s+)?"
    r"(?P<message>.*)$",
    re.IGNORECASE,
)

_SYSLOG_RE = re.compile(
    r"^(?P<ts>[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\s+"
    r"(?P<host>\S+)\s+"
    r"(?P<service>[A-Za-z0-9_.\-/]+(?:\[\d+\])?):\s*"
    r"(?P<message>.*)$"
)

_LEVEL_MAP = {
    "FATAL": "FATAL",
    "CRIT": "FATAL",
    "CRITICAL": "FATAL",
    "PANIC": "FATAL",
    "EMERG": "FATAL",
    "EMERGENCY": "FATAL",
    "ALERT": "FATAL",
    "SEVERE": "FATAL",
    "ERROR": "ERROR",
    "ERR": "ERROR",
    "FAIL": "ERROR",
    "FAILED": "ERROR",
    "FAILURE": "ERROR",
    "EXCEPTION": "ERROR",
    "WARN": "WARNING",
    "WARNING": "WARNING",
    "INFO": "INFO",
    "INFORMATION": "INFO",
    "DEBUG": "INFO",
    "TRACE": "INFO",
    "NOTICE": "INFO",
}

_FATAL_KEYWORDS = ("fatal", "panic", "out of memory", "oom killer", "segfault", "crash loop", "data corruption", "machine check")
_ERROR_KEYWORDS = ("error", "exception", "timeout", "failed", "failure", "uncorrectable", "refused", "eio")
_WARNING_KEYWORDS = ("warn", "warning", "retry", "slow response", "high disk", "climbing", "threshold")

# Fallback masking rules used if config is omitted.
_DEFAULT_MASKING_RULES: list[dict[str, str]] = [
    {"pattern": r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b", "replacement": "<UUID>"},
    {"pattern": r"\bblk_-?\d+\b", "replacement": "<BLK>"},
    {"pattern": r"\b(?:\d{1,3}\.){3}\d{1,3}:\d+\b", "replacement": "<IP_PORT>"},
    {"pattern": r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "replacement": "<IP>"},
    {"pattern": r"\b0x[0-9a-fA-F]+\b", "replacement": "<HEX>"},
    {"pattern": r"(?:/[A-Za-z0-9._-]+){2,}", "replacement": "<PATH>"},
    {"pattern": r"\b\d+(?:\.\d+)?\b", "replacement": "<NUM>"},
]

_DEFAULT_CRITICAL_KEYWORDS: tuple[str, ...] = (
    "fatal",
    "panic",
    "out of memory",
    "oom",
    "segfault",
    "uncorrectable",
    "machine check",
    "crash",
    "disk full",
    "data corruption",
    "failure",
    "exception",
    "timeout",
)


@dataclass
class ParseResult:
    """Container holding parsed logs plus ingestion/parsing quality counts."""

    df: pd.DataFrame
    detected_format: str
    total_lines: int
    parsed_lines: int
    malformed_lines: int
    skipped_blank_lines: int


def empty_log_dataframe() -> pd.DataFrame:
    """Return an empty DataFrame matching the canonical LogIQ log schema."""
    return pd.DataFrame(columns=list(CANONICAL_COLUMNS))


def _compile_masking_rules(config: LogIQConfig | None) -> list[tuple[re.Pattern[str], str]]:
    rules = config.masking_rules if (config and config.masking_rules) else _DEFAULT_MASKING_RULES
    return [(re.compile(rule["pattern"]), rule["replacement"]) for rule in rules]


def _get_critical_keywords(config: LogIQConfig | None) -> tuple[str, ...]:
    if config and config.critical_keywords:
        return tuple(config.critical_keywords)
    return _DEFAULT_CRITICAL_KEYWORDS


def normalize_level(raw_level: str | None, message: str = "") -> str:
    """Map arbitrary severity tokens or message text into INFO/WARNING/ERROR/FATAL."""
    if raw_level:
        mapped = _LEVEL_MAP.get(raw_level.strip().upper())
        if mapped:
            return mapped

    lower_msg = message.lower()
    if any(kw in lower_msg for kw in _FATAL_KEYWORDS):
        return "FATAL"
    if any(kw in lower_msg for kw in _ERROR_KEYWORDS):
        return "ERROR"
    if any(kw in lower_msg for kw in _WARNING_KEYWORDS):
        return "WARNING"
    return "INFO"


def normalize_message(
    message: str,
    compiled_rules: list[tuple[re.Pattern[str], str]],
) -> str:
    """Replace dynamic tokens (IPs, IDs, hex values, paths, numbers) with placeholders."""
    normalized = message.strip()
    for pattern, replacement in compiled_rules:
        normalized = pattern.sub(replacement, normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def detect_log_format(lines: Iterable[str], sample_size: int = 50) -> str:
    """Heuristically detect whether logs are ``bgl``, ``pipe``, or ``generic``."""
    bgl_hits = 0
    pipe_hits = 0
    checked = 0

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        checked += 1
        if _BGL_RE.match(stripped):
            bgl_hits += 1
        elif _PIPE_RE.match(stripped):
            pipe_hits += 1
        if checked >= sample_size:
            break

    if checked == 0:
        return "generic"
    if bgl_hits / checked >= 0.4:
        return "bgl"
    if pipe_hits / checked >= 0.4:
        return "pipe"
    return "generic"


def _parse_bgl_timestamp(raw_dt: str) -> pd.Timestamp | None:
    """Parse exact BGL datetime token ``YYYY-MM-DD-HH.MM.SS.ffffff``."""
    try:
        return pd.Timestamp(datetime.strptime(raw_dt, "%Y-%m-%d-%H.%M.%S.%f"))
    except ValueError:
        return parse_timestamp(raw_dt)


def parse_log_lines(
    lines: Iterable[str],
    log_format: LogFormat = "auto",
    config: LogIQConfig | None = None,
) -> ParseResult:
    """Parse an iterable of raw log lines into a normalized DataFrame."""
    raw_list = list(lines)
    total_lines = len(raw_list)
    if total_lines == 0:
        return ParseResult(
            df=empty_log_dataframe(),
            detected_format="generic",
            total_lines=0,
            parsed_lines=0,
            malformed_lines=0,
            skipped_blank_lines=0,
        )

    cfg = config
    if cfg is None:
        try:
            cfg = load_config()
        except Exception:
            cfg = None

    compiled_rules = _compile_masking_rules(cfg)
    critical_keywords = _get_critical_keywords(cfg)

    detected = detect_log_format(raw_list) if log_format == "auto" else log_format
    records: list[dict[str, object]] = []
    skipped_blank = 0
    malformed = 0
    last_ts: pd.Timestamp | None = None
    fallback_base = pd.Timestamp(datetime(2026, 1, 1, 0, 0, 0))

    for idx, line in enumerate(raw_list):
        stripped = line.strip()
        if not stripped:
            skipped_blank += 1
            continue

        ts: pd.Timestamp | None = None
        level = "INFO"
        service = "unknown"
        message = stripped
        is_bgl_alert = False
        matched = False

        if detected == "bgl":
            m = _BGL_RE.match(stripped)
            if m:
                ts = _parse_bgl_timestamp(m.group("dt"))
                is_bgl_alert = m.group("alert") != "-"
                service = m.group("component").lower()
                message = m.group("message").strip()
                level = normalize_level(m.group("level"), message)
                matched = ts is not None

        elif detected == "pipe":
            m = _PIPE_RE.match(stripped)
            if m:
                ts = parse_timestamp(m.group("ts"))
                service = m.group("service").strip()
                message = m.group("message").strip()
                level = normalize_level(m.group("level"), message)
                matched = ts is not None

        if not matched:
            # Try flexible generic parsers before counting line as malformed.
            m_pipe = _PIPE_RE.match(stripped)
            m_bgl = _BGL_RE.match(stripped) if not m_pipe else None
            m_gen = _GENERIC_TS_RE.match(stripped) if not (m_pipe or m_bgl) else None
            m_sys = _SYSLOG_RE.match(stripped) if not (m_pipe or m_bgl or m_gen) else None

            if m_pipe:
                ts = parse_timestamp(m_pipe.group("ts"))
                service = m_pipe.group("service").strip()
                message = m_pipe.group("message").strip()
                level = normalize_level(m_pipe.group("level"), message)
                matched = ts is not None
            elif m_bgl:
                ts = _parse_bgl_timestamp(m_bgl.group("dt"))
                is_bgl_alert = m_bgl.group("alert") != "-"
                service = m_bgl.group("component").lower()
                message = m_bgl.group("message").strip()
                level = normalize_level(m_bgl.group("level"), message)
                matched = ts is not None
            elif m_gen:
                ts = parse_timestamp(m_gen.group("ts"))
                service = (m_gen.group("service") or "system").split("[")[0].strip().rstrip(":")
                message = m_gen.group("message").strip()
                level = normalize_level(m_gen.group("level"), message)
                matched = ts is not None
            elif m_sys:
                ts = parse_timestamp(m_sys.group("ts"))
                service = m_sys.group("service").split("[")[0].strip()
                message = m_sys.group("message").strip()
                level = normalize_level(None, message)
                matched = ts is not None

        if not matched:
            malformed += 1
            # Keep malformed/unstructured line safely using last valid or synthetic timestamp.
            ts = last_ts + timedelta(seconds=1) if last_ts is not None else fallback_base + timedelta(seconds=idx)
            service = "unparsed"
            message = stripped
            level = normalize_level(None, stripped)
        else:
            last_ts = ts

        template = normalize_message(message, compiled_rules)
        lower_msg = message.lower()
        has_critical = any(kw in lower_msg for kw in critical_keywords)

        records.append(
            {
                "timestamp": ts,
                "level": level,
                "service": service,
                "message": message,
                "template": template,
                "has_critical_keyword": bool(has_critical),
                "is_bgl_alert": bool(is_bgl_alert),
                "raw_line": stripped,
            }
        )

    if not records:
        return ParseResult(
            df=empty_log_dataframe(),
            detected_format=detected,
            total_lines=total_lines,
            parsed_lines=0,
            malformed_lines=malformed,
            skipped_blank_lines=skipped_blank,
        )

    df = pd.DataFrame(records, columns=list(CANONICAL_COLUMNS))
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    return ParseResult(
        df=df,
        detected_format=detected,
        total_lines=total_lines,
        parsed_lines=total_lines - skipped_blank - malformed,
        malformed_lines=malformed,
        skipped_blank_lines=skipped_blank,
    )


def parse_log_text(
    text: str,
    log_format: LogFormat = "auto",
    config: LogIQConfig | None = None,
) -> ParseResult:
    """Parse raw multi-line log text into a normalized DataFrame."""
    if not text or not text.strip():
        return parse_log_lines([], log_format=log_format, config=config)
    return parse_log_lines(text.splitlines(), log_format=log_format, config=config)


def parse_log_file(
    file_path: str | Path,
    log_format: LogFormat = "auto",
    config: LogIQConfig | None = None,
) -> ParseResult:
    """Read and parse a local ``.log`` or ``.txt`` file safely."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Log file not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{path.suffix}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_log_text(text, log_format=log_format, config=config)
