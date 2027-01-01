"""Unit tests for LogIQ time-window feature extraction."""

from pathlib import Path

import numpy as np
import pytest

from logiq.features import (
    ALL_WINDOW_COLUMNS,
    FEATURE_COLUMNS,
    extract_window_features,
    get_feature_matrix,
)
from logiq.parser import parse_log_file, parse_log_text

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"


def test_extract_features_from_sample() -> None:
    parsed = parse_log_file(SAMPLES_DIR / "synthetic_mixed.log")
    wdf = extract_window_features(parsed.df, window_minutes=5)
    matrix = get_feature_matrix(wdf)

    assert len(wdf) == 36
    assert tuple(wdf.columns) == ALL_WINDOW_COLUMNS
    assert matrix.shape == (36, len(FEATURE_COLUMNS))
    assert np.isfinite(matrix).all()
    assert int(wdf["log_count"].sum()) == len(parsed.df)
    assert (wdf["error_fatal_ratio"] >= 0.0).all()
    assert (wdf["error_fatal_ratio"] <= 1.0).all()
    assert (wdf["template_entropy"] >= 0.0).all()


def test_empty_input_returns_empty_schema() -> None:
    empty_logs = parse_log_text("").df
    wdf = extract_window_features(empty_logs, window_minutes=5)
    matrix = get_feature_matrix(wdf)

    assert wdf.empty
    assert tuple(wdf.columns) == ALL_WINDOW_COLUMNS
    assert matrix.shape == (0, len(FEATURE_COLUMNS))


def test_single_log_window_is_safe() -> None:
    parsed = parse_log_text("2026-10-15 10:00:00 | FATAL | db-proxy | Out of memory crash")
    wdf = extract_window_features(parsed.df, window_minutes=5)
    matrix = get_feature_matrix(wdf)

    assert len(wdf) == 1
    assert np.isfinite(matrix).all()
    assert float(wdf["avg_interarrival_sec"].iloc[0]) == 0.0
    assert float(wdf["log_count_zscore"].iloc[0]) == 0.0
    assert int(wdf["fatal_count"].iloc[0]) == 1


def test_invalid_window_minutes_raises() -> None:
    parsed = parse_log_text("2026-10-15 10:00:00 | INFO | api | ok")
    with pytest.raises(ValueError):
        extract_window_features(parsed.df, window_minutes=0)
    with pytest.raises(ValueError):
        extract_window_features(parsed.df, window_minutes=-5)


def test_missing_required_columns_raises() -> None:
    import pandas as pd

    bad_df = pd.DataFrame({"timestamp": ["2026-10-15 10:00:00"]})
    with pytest.raises(ValueError):
        extract_window_features(bad_df, window_minutes=5)

