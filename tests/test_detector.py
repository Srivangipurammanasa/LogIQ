"""Unit tests for LogIQ Isolation Forest detector and risk scoring."""

from pathlib import Path

import pytest

from logiq.detector import classify_severity, detect_anomalies
from logiq.features import extract_window_features
from logiq.parser import parse_log_file, parse_log_text
from logiq.synthetic import generate_logs

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"


@pytest.mark.parametrize("use_scaler", [True, False])
def test_isolation_forest_on_synthetic_mixed(use_scaler: bool) -> None:
    parsed = parse_log_file(SAMPLES_DIR / "synthetic_mixed.log")
    wdf = extract_window_features(parsed.df, window_minutes=5)
    result = detect_anomalies(
        wdf,
        parsed.df,
        contamination=0.14,
        n_estimators=150,
        use_scaler=use_scaler,
        window_minutes=5,
    )

    assert result.detection_mode == "isolation_forest"
    assert result.total_windows == 36
    assert result.anomaly_windows >= 1
    assert 0.0 <= result.max_risk_score <= 100.0
    assert (result.scored_windows["risk_score"] >= 0.0).all()
    assert (result.scored_windows["risk_score"] <= 100.0).all()
    assert result.overall_severity in {"High", "Critical"}
    assert not result.suspicious_logs.empty
    assert "reason" in result.scored_windows.columns


def test_normal_logs_do_not_trigger_critical() -> None:
    raw = "\n".join(generate_logs(n_lines=1500, scenario="normal", seed=7, duration_minutes=180))
    parsed = parse_log_text(raw)
    wdf = extract_window_features(parsed.df, window_minutes=5)
    result = detect_anomalies(wdf, parsed.df, contamination=0.05, window_minutes=5)

    assert result.detection_mode == "isolation_forest"
    assert result.overall_severity != "Critical"
    assert 0.0 <= result.max_risk_score <= 100.0


def test_severity_classification_boundaries() -> None:
    assert classify_severity(-10.0) == "Low"
    assert classify_severity(0.0) == "Low"
    assert classify_severity(39.99) == "Low"
    assert classify_severity(40.0) == "Medium"
    assert classify_severity(64.99) == "Medium"
    assert classify_severity(65.0) == "High"
    assert classify_severity(84.99) == "High"
    assert classify_severity(85.0) == "Critical"
    assert classify_severity(120.0) == "Critical"


def test_insufficient_data_heuristic_fallback() -> None:
    raw = "\n".join(
        [
            "2026-10-15 10:00:00 | INFO | api | ok",
            "2026-10-15 10:01:00 | FATAL | db-proxy | Out of memory crash",
        ]
    )
    parsed = parse_log_text(raw)
    wdf = extract_window_features(parsed.df, window_minutes=5)
    result = detect_anomalies(wdf, parsed.df, window_minutes=5)

    assert result.detection_mode == "heuristic_fallback"
    assert result.total_windows == 1
    assert 0.0 <= result.max_risk_score <= 100.0
    assert result.overall_severity in {"High", "Critical"}


def test_empty_input_handling() -> None:
    empty_w = extract_window_features(parse_log_text("").df)
    result = detect_anomalies(empty_w)
    assert result.detection_mode == "empty"
    assert result.total_windows == 0
    assert result.anomaly_windows == 0
    assert result.max_risk_score == 0.0
    assert result.overall_severity == "Low"


def test_invalid_hyperparameters_raise() -> None:
    empty_w = extract_window_features(parse_log_text("").df)
    with pytest.raises(ValueError):
        detect_anomalies(empty_w, contamination=0.0)
    with pytest.raises(ValueError):
        detect_anomalies(empty_w, contamination=0.75)
    with pytest.raises(ValueError):
        detect_anomalies(empty_w, n_estimators=5)

