"""Isolation Forest anomaly detection, risk scoring, and suspicious log flagging.

Combines Scikit-learn's Isolation Forest (with optional StandardScaler) and
transparent severity/burst heuristics to produce:
- Normalized system risk scores strictly in [0, 100]
- Severity classifications: Low, Medium, High, Critical
- Human-readable reasons for anomalous windows and suspicious log entries
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from logiq.features import get_feature_matrix

DEFAULT_THRESHOLDS = {
    "medium": 40.0,
    "high": 65.0,
    "critical": 85.0,
}

MIN_WINDOWS_FOR_IFOREST = 5


@dataclass
class DetectionResult:
    """Container holding scored windows, suspicious logs, and run summary."""

    scored_windows: pd.DataFrame
    suspicious_logs: pd.DataFrame
    detection_mode: str
    total_windows: int
    anomaly_windows: int
    max_risk_score: float
    overall_severity: str
    summary_note: str


def classify_severity(risk_score: float, thresholds: dict[str, float] | None = None) -> str:
    """Map a 0-100 risk score into Low, Medium, High, or Critical."""
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    score = float(np.clip(risk_score, 0.0, 100.0))
    if score >= th["critical"]:
        return "Critical"
    if score >= th["high"]:
        return "High"
    if score >= th["medium"]:
        return "Medium"
    return "Low"


def _validate_params(contamination: float, n_estimators: int) -> None:
    if not (0.0 < contamination <= 0.5):
        raise ValueError(f"contamination must be in (0.0, 0.5], got {contamination!r}.")
    if not isinstance(n_estimators, int) or n_estimators < 10:
        raise ValueError(f"n_estimators must be an integer >= 10, got {n_estimators!r}.")


def _build_window_reason(row: pd.Series) -> str:
    """Generate a concise, explainable reason string for a scored time window."""
    reasons: list[str] = []

    fatal_cnt = int(row.get("fatal_count", 0))
    error_cnt = int(row.get("error_count", 0))
    err_ratio = float(row.get("error_fatal_ratio", 0.0))
    crit_cnt = int(row.get("critical_keyword_count", 0))
    z_log = float(row.get("log_count_zscore", 0.0))
    z_err = float(row.get("error_ratio_zscore", 0.0))
    is_anom = bool(row.get("is_anomaly", False))

    if fatal_cnt > 0:
        reasons.append(f"{fatal_cnt} FATAL event(s)")
    if err_ratio >= 0.25 or error_cnt >= 5:
        reasons.append(f"elevated error rate ({err_ratio * 100:.1f}%)")
    if crit_cnt >= 3:
        reasons.append(f"{crit_cnt} critical keyword hit(s)")
    if abs(z_log) >= 2.0:
        direction = "spike" if z_log > 0 else "drop"
        reasons.append(f"log volume {direction} (z={z_log:.1f})")
    if z_err >= 1.5 and "elevated error rate" not in " ".join(reasons):
        reasons.append(f"abnormal error deviation (z={z_err:.1f})")
    if is_anom and not reasons:
        reasons.append("statistical outlier detected by Isolation Forest")

    return "; ".join(reasons) if reasons else "Normal baseline activity"


def _compute_severity_signals(wdf: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute bounded [0, 1] severity, error-rate, and critical-keyword signals."""
    sev = np.clip(wdf["severity_score"].to_numpy(dtype=np.float64) / 3.0, 0.0, 1.0)
    err = np.clip(wdf["error_fatal_ratio"].to_numpy(dtype=np.float64) / 0.65, 0.0, 1.0)
    crit = np.clip(wdf["critical_keyword_ratio"].to_numpy(dtype=np.float64) / 0.50, 0.0, 1.0)
    return sev, err, crit


def _identify_suspicious_logs(
    logs_df: pd.DataFrame | None,
    scored_windows: pd.DataFrame,
    window_minutes: int,
) -> pd.DataFrame:
    """Flag individual log lines belonging to anomalous windows or high-severity events."""
    empty_cols = [
        "timestamp",
        "level",
        "service",
        "message",
        "template",
        "window_start",
        "window_risk_score",
        "window_severity",
        "reason",
    ]
    if logs_df is None or logs_df.empty or scored_windows.empty:
        return pd.DataFrame(columns=empty_cols)

    df = logs_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).copy()
    if df.empty:
        return pd.DataFrame(columns=empty_cols)

    freq = f"{window_minutes}min"
    df["window_start"] = df["timestamp"].dt.floor(freq)

    win_lookup = scored_windows.loc[
        :, ["window_start", "risk_score", "severity", "is_anomaly"]
    ].rename(
        columns={
            "risk_score": "window_risk_score",
            "severity": "window_severity",
        }
    )
    merged = df.merge(win_lookup, on="window_start", how="left")

    # Compute template rarity so unusual single log lines can also be surfaced.
    template_counts = merged["template"].value_counts()
    rare_templates = set(template_counts[template_counts <= max(2, int(len(merged) * 0.005))].index)

    suspicious_rows: list[dict[str, object]] = []
    for _, row in merged.iterrows():
        reasons: list[str] = []
        is_anom_win = bool(row.get("is_anomaly", False))
        lvl = str(row.get("level", "INFO"))
        has_crit = bool(row.get("has_critical_keyword", False))
        tpl = str(row.get("template", ""))
        is_bgl_alert = bool(row.get("is_bgl_alert", False))

        if is_anom_win and lvl in {"WARNING", "ERROR", "FATAL"}:
            reasons.append(f"Inside anomalous window ({row.get('window_severity', 'Low')})")
        if lvl == "FATAL":
            reasons.append("FATAL severity")
        elif lvl == "ERROR":
            reasons.append("ERROR severity")
        if has_crit:
            reasons.append("Critical keyword")
        if is_bgl_alert:
            reasons.append("BGL alert tag")
        if tpl in rare_templates and lvl != "INFO":
            reasons.append("Rare event template")

        if reasons:
            suspicious_rows.append(
                {
                    "timestamp": row["timestamp"],
                    "level": lvl,
                    "service": row.get("service", "unknown"),
                    "message": row.get("message", ""),
                    "template": tpl,
                    "window_start": row["window_start"],
                    "window_risk_score": float(row.get("window_risk_score", 0.0) or 0.0),
                    "window_severity": str(row.get("window_severity", "Low") or "Low"),
                    "reason": "; ".join(reasons),
                }
            )

    if not suspicious_rows:
        return pd.DataFrame(columns=empty_cols)

    out = pd.DataFrame(suspicious_rows, columns=empty_cols)
    return out.sort_values(
        ["window_risk_score", "timestamp"], ascending=[False, True]
    ).reset_index(drop=True)


def detect_anomalies(
    windows_df: pd.DataFrame,
    logs_df: pd.DataFrame | None = None,
    *,
    contamination: float = 0.12,
    n_estimators: int = 200,
    use_scaler: bool = True,
    random_state: int = 42,
    window_minutes: int = 5,
    thresholds: dict[str, float] | None = None,
) -> DetectionResult:
    """Run Isolation Forest anomaly detection and 0-100 risk scoring on window features.

    Gracefully falls back to deterministic severity scoring when fewer than
    ``MIN_WINDOWS_FOR_IFOREST`` windows are available, so short uploads and early
    live-replay ticks still render safely without errors.
    """
    _validate_params(contamination, n_estimators)
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}

    if windows_df is None or windows_df.empty:
        return DetectionResult(
            scored_windows=pd.DataFrame(),
            suspicious_logs=pd.DataFrame(),
            detection_mode="empty",
            total_windows=0,
            anomaly_windows=0,
            max_risk_score=0.0,
            overall_severity="Low",
            summary_note="No log windows available for anomaly detection.",
        )

    scored = windows_df.copy().reset_index(drop=True)
    X = get_feature_matrix(scored)
    n_windows = len(scored)
    sev_norm, err_norm, crit_norm = _compute_severity_signals(scored)

    if n_windows < MIN_WINDOWS_FOR_IFOREST:
        # Too few time windows for reliable tree isolation; use transparent heuristic.
        risk_scores = np.clip(
            100.0 * (0.50 * sev_norm + 0.30 * err_norm + 0.20 * crit_norm),
            0.0,
            100.0,
        )
        scored["anomaly_score_raw"] = 0.0
        scored["is_anomaly"] = risk_scores >= th["medium"]
        detection_mode = "heuristic_fallback"
        summary_note = (
            f"Only {n_windows} time window(s) available (minimum {MIN_WINDOWS_FOR_IFOREST} "
            "for Isolation Forest); applied severity heuristic fallback."
        )
    else:
        # Optional StandardScaler so large-magnitude counts do not dominate ratios.
        X_model = StandardScaler().fit_transform(X) if use_scaler else X
        X_model = np.nan_to_num(X_model, nan=0.0, posinf=0.0, neginf=0.0)

        model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=1,
        )
        preds = model.fit_predict(X_model)  # -1 = anomaly, 1 = normal
        raw_scores = -model.decision_function(X_model)  # higher = more anomalous

        score_min = float(np.min(raw_scores))
        score_max = float(np.max(raw_scores))
        if (score_max - score_min) > 1e-12:
            if_norm = (raw_scores - score_min) / (score_max - score_min)
        else:
            if_norm = np.zeros_like(raw_scores)

        flag_bonus = (preds == -1).astype(np.float64)

        # Blend model outlierness with severity signals so healthy datasets stay Low/Medium
        # while genuine multi-error/FATAL episodes clearly rise to High/Critical.
        risk_scores = 100.0 * (
            0.40 * if_norm
            + 0.15 * flag_bonus
            + 0.25 * sev_norm
            + 0.12 * err_norm
            + 0.08 * crit_norm
        )
        risk_scores = np.clip(risk_scores, 0.0, 100.0)

        scored["anomaly_score_raw"] = np.round(raw_scores, 6)
        scored["is_anomaly"] = preds == -1
        detection_mode = "isolation_forest"
        scaler_label = "with StandardScaler" if use_scaler else "without StandardScaler"
        summary_note = (
            f"Analyzed {n_windows} time window(s) using Isolation Forest ({scaler_label}, "
            f"contamination={contamination:.2f}, n_estimators={n_estimators})."
        )

    scored["risk_score"] = np.round(risk_scores, 2)
    scored["severity"] = [classify_severity(s, th) for s in scored["risk_score"]]
    scored["reason"] = scored.apply(_build_window_reason, axis=1)

    anomaly_windows = int(scored["is_anomaly"].sum())
    max_risk = float(np.clip(scored["risk_score"].max(), 0.0, 100.0))
    overall_sev = classify_severity(max_risk, th)

    suspicious = _identify_suspicious_logs(logs_df, scored, window_minutes=window_minutes)

    return DetectionResult(
        scored_windows=scored,
        suspicious_logs=suspicious,
        detection_mode=detection_mode,
        total_windows=n_windows,
        anomaly_windows=anomaly_windows,
        max_risk_score=round(max_risk, 2),
        overall_severity=overall_sev,
        summary_note=summary_note,
    )

