"""Time-window feature extraction for LogIQ using Pandas and NumPy.

Aggregates parsed log rows into fixed time windows and derives statistical,
severity, template-diversity, and burst features suitable for Isolation Forest
anomaly detection and dashboard visualization.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_LOG_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "level",
    "service",
    "message",
    "template",
)

# Exact numeric columns passed into the Isolation Forest model.
FEATURE_COLUMNS: tuple[str, ...] = (
    "log_count",
    "info_count",
    "warning_count",
    "error_count",
    "fatal_count",
    "warning_ratio",
    "error_ratio",
    "fatal_ratio",
    "error_fatal_ratio",
    "severity_score",
    "unique_templates",
    "unique_services",
    "template_entropy",
    "critical_keyword_count",
    "critical_keyword_ratio",
    "avg_interarrival_sec",
    "std_interarrival_sec",
    "error_count_delta",
    "log_count_zscore",
    "error_ratio_zscore",
)

WINDOW_METADATA_COLUMNS: tuple[str, ...] = (
    "window_start",
    "window_end",
    "bgl_alert_count",
    "top_service",
    "top_template",
    "sample_message",
)

ALL_WINDOW_COLUMNS: tuple[str, ...] = WINDOW_METADATA_COLUMNS + FEATURE_COLUMNS

_LEVEL_SEVERITY_WEIGHT = {
    "INFO": 0.0,
    "WARNING": 1.0,
    "ERROR": 3.0,
    "FATAL": 6.0,
}


def empty_window_dataframe() -> pd.DataFrame:
    """Return an empty DataFrame with the canonical LogIQ window-feature schema."""
    return pd.DataFrame(columns=list(ALL_WINDOW_COLUMNS))


def _shannon_entropy(series: pd.Series) -> float:
    """Compute Shannon entropy (bits) of template frequencies in a window."""
    if series.empty:
        return 0.0
    counts = series.value_counts(dropna=True).to_numpy(dtype=np.float64)
    total = counts.sum()
    if total <= 0.0:
        return 0.0
    probs = counts / total
    probs = probs[probs > 0.0]
    return float(-np.sum(probs * np.log2(probs)))


def _safe_zscore(values: pd.Series) -> pd.Series:
    """Compute z-score safely; returns 0.0 when variance is zero or data is tiny."""
    arr = values.to_numpy(dtype=np.float64)
    if arr.size < 2:
        return pd.Series(np.zeros(arr.size, dtype=np.float64), index=values.index)
    std = float(np.std(arr))
    if std <= 1e-12:
        return pd.Series(np.zeros(arr.size, dtype=np.float64), index=values.index)
    mean = float(np.mean(arr))
    return pd.Series((arr - mean) / std, index=values.index)


def _pick_representative_message(group: pd.DataFrame) -> str:
    """Pick the highest-severity message inside a window for alert previews."""
    ordered = group.assign(_w=group["level"].map(_LEVEL_SEVERITY_WEIGHT).fillna(0.0))
    best_row = ordered.sort_values(["_w", "timestamp"], ascending=[False, True]).iloc[0]
    return str(best_row["message"])[:240]


def extract_window_features(
    logs_df: pd.DataFrame,
    window_minutes: int = 5,
) -> pd.DataFrame:
    """Aggregate parsed log entries into fixed time-window feature rows.

    Parameters
    ----------
    logs_df:
        Parsed log DataFrame matching the canonical schema from ``logiq.parser``.
    window_minutes:
        Bucket width in minutes (must be a positive integer).
    """
    if not isinstance(window_minutes, int) or window_minutes < 1:
        raise ValueError(f"window_minutes must be a positive integer, got {window_minutes!r}.")

    if logs_df is None or logs_df.empty:
        return empty_window_dataframe()

    missing = [col for col in REQUIRED_LOG_COLUMNS if col not in logs_df.columns]
    if missing:
        raise ValueError(f"Input logs DataFrame is missing required columns: {missing}")

    df = logs_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if df.empty:
        return empty_window_dataframe()

    if "has_critical_keyword" not in df.columns:
        df["has_critical_keyword"] = False
    if "is_bgl_alert" not in df.columns:
        df["is_bgl_alert"] = False

    freq = f"{window_minutes}min"
    df["window_start"] = df["timestamp"].dt.floor(freq)

    rows: list[dict[str, object]] = []
    window_delta = pd.Timedelta(minutes=window_minutes)

    for window_start, group in df.groupby("window_start", sort=True):
        log_count = int(len(group))
        level_counts = group["level"].value_counts()

        info_count = int(level_counts.get("INFO", 0))
        warning_count = int(level_counts.get("WARNING", 0))
        error_count = int(level_counts.get("ERROR", 0))
        fatal_count = int(level_counts.get("FATAL", 0))

        warning_ratio = warning_count / log_count
        error_ratio = error_count / log_count
        fatal_ratio = fatal_count / log_count
        error_fatal_ratio = (error_count + fatal_count) / log_count

        sev_weights = group["level"].map(_LEVEL_SEVERITY_WEIGHT).fillna(0.0).to_numpy(dtype=np.float64)
        severity_score = float(np.mean(sev_weights))

        unique_templates = int(group["template"].nunique())
        unique_services = int(group["service"].nunique())
        template_entropy = _shannon_entropy(group["template"])

        crit_count = int(group["has_critical_keyword"].astype(bool).sum())
        crit_ratio = crit_count / log_count
        bgl_alerts = int(group["is_bgl_alert"].astype(bool).sum())

        # Inter-arrival timing in seconds (0.0 for single-event windows).
        diffs = group["timestamp"].sort_values().diff().dt.total_seconds().dropna().to_numpy(dtype=np.float64)
        if diffs.size > 0:
            avg_ia = float(np.mean(diffs))
            std_ia = float(np.std(diffs))
        else:
            avg_ia = 0.0
            std_ia = 0.0

        top_service = str(group["service"].value_counts().index[0])
        top_template = str(group["template"].value_counts().index[0])
        sample_msg = _pick_representative_message(group)

        rows.append(
            {
                "window_start": window_start,
                "window_end": window_start + window_delta,
                "bgl_alert_count": bgl_alerts,
                "top_service": top_service,
                "top_template": top_template,
                "sample_message": sample_msg,
                "log_count": log_count,
                "info_count": info_count,
                "warning_count": warning_count,
                "error_count": error_count,
                "fatal_count": fatal_count,
                "warning_ratio": round(warning_ratio, 6),
                "error_ratio": round(error_ratio, 6),
                "fatal_ratio": round(fatal_ratio, 6),
                "error_fatal_ratio": round(error_fatal_ratio, 6),
                "severity_score": round(severity_score, 6),
                "unique_templates": unique_templates,
                "unique_services": unique_services,
                "template_entropy": round(template_entropy, 6),
                "critical_keyword_count": crit_count,
                "critical_keyword_ratio": round(crit_ratio, 6),
                "avg_interarrival_sec": round(avg_ia, 6),
                "std_interarrival_sec": round(std_ia, 6),
                # Filled below across chronological window sequence.
                "error_count_delta": 0.0,
                "log_count_zscore": 0.0,
                "error_ratio_zscore": 0.0,
            }
        )

    windows_df = pd.DataFrame(rows, columns=list(ALL_WINDOW_COLUMNS)).sort_values("window_start").reset_index(drop=True)

    # Burst & relative deviation features across windows.
    windows_df["error_count_delta"] = (
        (windows_df["error_count"] + windows_df["fatal_count"]).diff().fillna(0.0).astype(float)
    )
    windows_df["log_count_zscore"] = _safe_zscore(windows_df["log_count"]).round(6)
    windows_df["error_ratio_zscore"] = _safe_zscore(windows_df["error_fatal_ratio"]).round(6)
    return windows_df


def get_feature_matrix(windows_df: pd.DataFrame) -> np.ndarray:
    """Extract a clean finite 2D NumPy feature matrix for Scikit-learn models."""
    if windows_df is None or windows_df.empty:
        return np.empty((0, len(FEATURE_COLUMNS)), dtype=np.float64)

    missing = [col for col in FEATURE_COLUMNS if col not in windows_df.columns]
    if missing:
        raise ValueError(f"Window DataFrame is missing feature columns: {missing}")

    matrix = windows_df.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)

