"""Integration tests for LogIQ SQLite persistence using temporary databases."""

from pathlib import Path

import pytest

from logiq.database import (
    clear_alerts,
    delete_alert,
    fetch_alerts,
    fetch_runs,
    get_journal_mode,
    init_db,
    save_alerts,
    save_analysis_run,
    update_alert_status,
)
from logiq.detector import detect_anomalies
from logiq.features import extract_window_features
from logiq.parser import parse_log_file

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"


def _sample_detection():
    parsed = parse_log_file(SAMPLES_DIR / "synthetic_mixed.log")
    wdf = extract_window_features(parsed.df, window_minutes=5)
    det = detect_anomalies(wdf, parsed.df, contamination=0.14, window_minutes=5)
    return parsed, det


def test_wal_mode_enabled(tmp_path: Path) -> None:
    db_path = tmp_path / "logiq_wal.db"
    init_db(db_path)
    assert get_journal_mode(db_path) == "wal"


def test_full_alert_lifecycle_and_deduplication(tmp_path: Path) -> None:
    db_path = tmp_path / "logiq_test.db"
    parsed, det = _sample_detection()

    run_id = save_analysis_run(
        source_name="synthetic_mixed.log",
        log_format=parsed.detected_format,
        total_logs=len(parsed.df),
        anomaly_windows=det.anomaly_windows,
        max_risk_score=det.max_risk_score,
        overall_severity=det.overall_severity,
        contamination=0.14,
        window_minutes=5,
        db_path=db_path,
    )
    inserted_first = save_alerts(run_id, "synthetic_mixed.log", det.scored_windows, db_path=db_path)
    inserted_second = save_alerts(run_id, "synthetic_mixed.log", det.scored_windows, db_path=db_path)

    assert run_id >= 1
    assert inserted_first >= 1
    assert inserted_second == 0  # duplicate windows skipped

    runs = fetch_runs(db_path=db_path)
    all_alerts = fetch_alerts(db_path=db_path)
    high_crit = fetch_alerts(severities=["High", "Critical"], db_path=db_path)

    assert len(runs) == 1
    assert len(all_alerts) == inserted_first
    assert not high_crit.empty
    assert set(high_crit["severity"]).issubset({"High", "Critical"})

    target_id = int(all_alerts["alert_id"].iloc[0])
    assert update_alert_status(target_id, "Acknowledged", db_path=db_path) is True
    assert update_alert_status(target_id, "Resolved", db_path=db_path) is True
    assert len(fetch_alerts(statuses=["Resolved"], db_path=db_path)) == 1

    with pytest.raises(ValueError):
        update_alert_status(target_id, "INVALID_STATUS", db_path=db_path)

    assert delete_alert(target_id, db_path=db_path) is True
    assert delete_alert(target_id, db_path=db_path) is False
    assert len(fetch_alerts(db_path=db_path)) == inserted_first - 1

    cleared = clear_alerts(clear_runs=True, db_path=db_path)
    assert cleared == inserted_first - 1
    assert fetch_alerts(db_path=db_path).empty
    assert fetch_runs(db_path=db_path).empty


def test_parameterized_queries_resist_sql_injection(tmp_path: Path) -> None:
    db_path = tmp_path / "logiq_sqli.db"
    payload = "'; DROP TABLE alerts; --"

    run_id = save_analysis_run(payload, "generic", 5, 0, 10.0, "Low", 0.1, 5, db_path=db_path)
    assert run_id == 1
    assert fetch_alerts(severities=[payload], db_path=db_path).empty
    assert fetch_alerts(statuses=[payload], db_path=db_path).empty
    assert len(fetch_runs(db_path=db_path)) == 1

