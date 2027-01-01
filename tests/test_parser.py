"""Unit tests for LogIQ log parsing, normalization, and severity mapping."""

from pathlib import Path

import pytest

from logiq.parser import (
    CANONICAL_COLUMNS,
    detect_log_format,
    normalize_level,
    parse_log_file,
    parse_log_text,
)

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"


def test_parse_synthetic_mixed_sample() -> None:
    res = parse_log_file(SAMPLES_DIR / "synthetic_mixed.log")
    assert res.detected_format == "pipe"
    assert res.total_lines == 2400
    assert res.parsed_lines == 2400
    assert res.malformed_lines == 0
    assert tuple(res.df.columns) == CANONICAL_COLUMNS
    assert set(res.df["level"]).issubset({"INFO", "WARNING", "ERROR", "FATAL"})
    assert res.df["template"].nunique() < 60  # dynamic tokens masked cleanly


def test_parse_bgl_sample() -> None:
    res = parse_log_file(SAMPLES_DIR / "bgl_sample.log")
    assert res.detected_format == "bgl"
    assert res.total_lines == 1200
    assert res.parsed_lines == 1200
    assert res.malformed_lines == 0
    assert int(res.df["is_bgl_alert"].sum()) > 0
    assert int(res.df["has_critical_keyword"].sum()) > 0


def test_parse_generic_syslog_and_malformed_lines() -> None:
    raw = "\n".join(
        [
            "2026-10-15 10:00:01 DEBUG auth: starting session",
            "2026-10-15 10:00:02 WARN cache[42]: slow response 850ms",
            "2026-10-15 10:00:03 ERR db: connection timeout to 10.0.0.5:5432",
            "2026-10-15 10:00:04 CRIT kernel: panic out of memory",
            "Oct 15 10:00:05 web01 nginx[1234]: failed to bind port 80",
            "garbled unparseable line without timestamp",
            "   ",
        ]
    )
    res = parse_log_text(raw)
    assert res.detected_format == "generic"
    assert res.parsed_lines == 5
    assert res.malformed_lines == 1
    assert res.skipped_blank_lines == 1
    assert list(res.df["level"]) == ["INFO", "WARNING", "ERROR", "FATAL", "ERROR", "INFO"]
    assert "<IP_PORT>" in res.df.iloc[2]["template"]
    assert res.df.iloc[1]["service"] == "cache"
    assert bool(res.df.iloc[3]["has_critical_keyword"]) is True


def test_normalize_level_aliases_and_keywords() -> None:
    assert normalize_level("debug") == "INFO"
    assert normalize_level("WARN") == "WARNING"
    assert normalize_level("err") == "ERROR"
    assert normalize_level("CRIT") == "FATAL"
    assert normalize_level(None, "kernel panic detected") == "FATAL"
    assert normalize_level(None, "request timeout after 5s") == "ERROR"
    assert normalize_level(None, "retrying connection") == "WARNING"
    assert normalize_level(None, "health check ok") == "INFO"


def test_detect_log_format() -> None:
    assert detect_log_format(["2026-10-15 08:00:00 | INFO | api | ok"]) == "pipe"
    assert (
        detect_log_format(
            [
                "- 1792031400 2026.10.15 R02-M1-N0 2026-10-15-08.00.00.000000 "
                "R02-M1-N0 RAS KERNEL INFO ok"
            ]
        )
        == "bgl"
    )
    assert detect_log_format([]) == "generic"


def test_empty_input_returns_empty_canonical_df() -> None:
    res = parse_log_text("   \n\n  ")
    assert res.df.empty
    assert tuple(res.df.columns) == CANONICAL_COLUMNS
    assert res.parsed_lines == 0


def test_parse_log_file_validation() -> None:
    bad_ext = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with pytest.raises(ValueError):
        parse_log_file(bad_ext)
    with pytest.raises(FileNotFoundError):
        parse_log_file(SAMPLES_DIR / "does_not_exist.log")

