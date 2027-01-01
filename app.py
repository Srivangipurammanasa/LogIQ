"""LogIQ — Intelligent System Failure Prediction & Log Anomaly Detection Dashboard.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure local src/ package is importable regardless of launch directory.
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from logiq.charts import (
    build_anomaly_timeline,
    build_level_stacked_bar,
    build_risk_gauge,
    build_service_error_chart,
    build_severity_breakdown,
)
from logiq.config import load_config
from logiq.database import (
    VALID_SEVERITIES,
    VALID_STATUSES,
    DatabaseError,
    clear_alerts,
    delete_alert,
    fetch_alerts,
    fetch_runs,
    init_db,
    save_alerts,
    save_analysis_run,
    update_alert_status,
)
from logiq.detector import DetectionResult, detect_anomalies
from logiq.features import extract_window_features
from logiq.parser import ParseResult, parse_log_text
from logiq.synthetic import VALID_SCENARIOS, generate_logs, save_sample_files
from logiq.utils.validators import validate_upload


def _init_session_state() -> None:
    defaults = {
        "parse_result": None,
        "detection_result": None,
        "source_name": "",
        "analysis_params": {},
        "last_saved_msg": "",
        "replay_running": False,
        "replay_cursor": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _ensure_samples_exist(samples_dir: Path) -> tuple[Path, Path]:
    mixed_path = samples_dir / "synthetic_mixed.log"
    bgl_path = samples_dir / "bgl_sample.log"
    if not mixed_path.exists() or not bgl_path.exists():
        save_sample_files(output_dir=samples_dir)
    return mixed_path, bgl_path


def _run_pipeline(
    raw_text: str,
    source_name: str,
    log_format: str,
    window_minutes: int,
    contamination: float,
    n_estimators: int,
    use_scaler: bool,
    auto_save: bool,
    cfg,
) -> None:
    parse_res = parse_log_text(raw_text, log_format=log_format, config=cfg)
    windows_df = extract_window_features(parse_res.df, window_minutes=window_minutes)
    thresholds = cfg.scoring.get("thresholds", {"medium": 40.0, "high": 65.0, "critical": 85.0})

    det_res = detect_anomalies(
        windows_df,
        parse_res.df,
        contamination=contamination,
        n_estimators=n_estimators,
        use_scaler=use_scaler,
        random_state=cfg.random_state,
        window_minutes=window_minutes,
        thresholds=thresholds,
    )

    st.session_state["parse_result"] = parse_res
    st.session_state["detection_result"] = det_res
    st.session_state["source_name"] = source_name
    st.session_state["analysis_params"] = {
        "window_minutes": window_minutes,
        "contamination": contamination,
        "n_estimators": n_estimators,
        "use_scaler": use_scaler,
        "thresholds": thresholds,
    }
    # Reset live replay cursor cleanly for newly loaded logs.
    st.session_state["replay_running"] = False
    st.session_state["replay_cursor"] = min(200, len(parse_res.df))

    saved_msg = ""
    if auto_save and det_res.total_windows > 0:
        try:
            run_id = save_analysis_run(
                source_name=source_name,
                log_format=parse_res.detected_format,
                total_logs=len(parse_res.df),
                anomaly_windows=det_res.anomaly_windows,
                max_risk_score=det_res.max_risk_score,
                overall_severity=det_res.overall_severity,
                contamination=contamination,
                window_minutes=window_minutes,
                db_path=cfg.paths.db_path,
            )
            new_alerts = save_alerts(
                run_id=run_id,
                source_name=source_name,
                scored_windows=det_res.scored_windows,
                min_severity="Medium",
                db_path=cfg.paths.db_path,
            )
            saved_msg = f"Saved Run #{run_id} to SQLite ({new_alerts} new alert(s), duplicates skipped)."
        except DatabaseError as exc:
            saved_msg = f"SQLite save warning: {exc}"
    st.session_state["last_saved_msg"] = saved_msg


def _severity_badge_color(severity: str) -> str:
    return {
        "Low": "#22C55E",
        "Medium": "#F59E0B",
        "High": "#F97316",
        "Critical": "#EF4444",
    }.get(severity, "#38BDF8")


def main() -> None:
    st.set_page_config(
        page_title="LogIQ — Log Anomaly Detection",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    cfg = load_config(root_dir=PROJECT_ROOT)
    init_db(cfg.paths.db_path)
    _init_session_state()
    mixed_path, bgl_path = _ensure_samples_exist(cfg.paths.samples_dir)

    st.title("LogIQ — Intelligent Log Anomaly Detection")
    st.caption(
        "Local, offline-first system failure & anomaly monitoring powered by "
        "Pandas, NumPy, Scikit-learn (Isolation Forest), Plotly, and SQLite."
    )

    # ---- Sidebar Controls ----
    with st.sidebar:
        st.header("Data Source")
        source_mode = st.radio(
            "Select log input",
            options=[
                "Sample: synthetic_mixed.log",
                "Sample: bgl_sample.log",
                "Generate Synthetic Scenario",
                "Upload .log / .txt File",
            ],
            index=0,
        )

        uploaded_file = None
        gen_scenario = "mixed"
        gen_lines = 1800
        gen_seed = 42

        if source_mode == "Generate Synthetic Scenario":
            gen_scenario = st.selectbox("Scenario", options=list(VALID_SCENARIOS), index=5)
            gen_lines = st.slider("Number of log lines", min_value=200, max_value=5000, value=1800, step=200)
            gen_seed = int(st.number_input("Random seed", min_value=1, max_value=99999, value=42))
        elif source_mode == "Upload .log / .txt File":
            uploaded_file = st.file_uploader("Choose a .log or .txt file", type=["log", "txt"])

        st.divider()
        st.header("Detection Settings")
        log_format = st.selectbox("Parser format", options=["auto", "pipe", "bgl", "generic"], index=0)
        window_minutes = st.slider(
            "Time window (minutes)",
            min_value=1,
            max_value=30,
            value=int(cfg.features.get("window_minutes", 5)),
        )
        contamination = st.slider(
            "Contamination factor",
            min_value=0.02,
            max_value=0.50,
            value=float(cfg.ml.get("default_contamination", 0.12)),
            step=0.01,
            help="Estimated fraction of anomalous time windows for Isolation Forest.",
        )
        n_estimators = st.slider(
            "Isolation Forest trees",
            min_value=50,
            max_value=400,
            value=int(cfg.ml.get("n_estimators", 200)),
            step=50,
        )
        use_scaler = st.checkbox(
            "Use StandardScaler",
            value=bool(cfg.ml.get("use_scaler", True)),
            help="Optional feature scaling before Isolation Forest.",
        )
        auto_save = st.checkbox("Auto-save alerts to SQLite", value=True)

        run_clicked = st.button("Run Analysis", type="primary", width="stretch")

    # Auto-load the default bundled sample on first open so dashboard is immediately rich.
    if run_clicked or st.session_state["detection_result"] is None:
        raw_text: str | None = None
        source_name = ""

        try:
            if source_mode == "Sample: synthetic_mixed.log":
                raw_text = mixed_path.read_text(encoding="utf-8", errors="replace")
                source_name = "synthetic_mixed.log"
            elif source_mode == "Sample: bgl_sample.log":
                raw_text = bgl_path.read_text(encoding="utf-8", errors="replace")
                source_name = "bgl_sample.log"
            elif source_mode == "Generate Synthetic Scenario":
                lines = generate_logs(n_lines=gen_lines, scenario=gen_scenario, seed=gen_seed)
                raw_text = "\n".join(lines)
                source_name = f"synthetic_{gen_scenario}_seed{gen_seed}.log"
            elif source_mode == "Upload .log / .txt File":
                if uploaded_file is not None:
                    max_mb = int(cfg.ingestion.get("max_upload_mb", 50))
                    ok, msg = validate_upload(uploaded_file.name, uploaded_file.size, max_upload_mb=max_mb)
                    if not ok:
                        st.error(msg)
                    else:
                        raw_text = uploaded_file.getvalue().decode("utf-8", errors="replace")
                        source_name = uploaded_file.name
                elif run_clicked:
                    st.warning("Please upload a `.log` or `.txt` file first.")

            if raw_text is not None:
                with st.spinner(f"Parsing and analyzing {source_name}..."):
                    _run_pipeline(
                        raw_text=raw_text,
                        source_name=source_name,
                        log_format=log_format,
                        window_minutes=window_minutes,
                        contamination=contamination,
                        n_estimators=n_estimators,
                        use_scaler=use_scaler,
                        auto_save=auto_save,
                        cfg=cfg,
                    )
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

    parse_res: ParseResult | None = st.session_state["parse_result"]
    det_res: DetectionResult | None = st.session_state["detection_result"]
    params = st.session_state["analysis_params"]

    if st.session_state["last_saved_msg"]:
        st.success(st.session_state["last_saved_msg"])

    # ---- Top KPI Row ----
    if det_res is not None and parse_res is not None:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(
            "Logs Parsed",
            f"{len(parse_res.df):,}",
            help=f"Format: {parse_res.detected_format} | Malformed: {parse_res.malformed_lines}",
        )
        c2.metric("Time Windows", f"{det_res.total_windows:,}")
        c3.metric("Anomalous Windows", f"{det_res.anomaly_windows:,}")
        c4.metric("Peak Risk Score", f"{det_res.max_risk_score:.1f} / 100")
        sev_color = _severity_badge_color(det_res.overall_severity)
        c5.markdown(
            f"""
            <div style="padding: 8px 12px; border-radius: 8px; border: 1px solid {sev_color}; text-align: center;">
                <div style="font-size: 12px; color: #9CA3AF;">Overall Severity</div>
                <div style="font-size: 24px; font-weight: 700; color: {sev_color};">{det_res.overall_severity}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info(
            f"**Source:** `{st.session_state['source_name']}` | "
            f"**Format:** `{parse_res.detected_format}` | "
            f"**Mode:** `{det_res.detection_mode}` — {det_res.summary_note}"
        )

    # ---- Dashboard Tabs ----
    tab_overview, tab_suspicious, tab_replay, tab_alerts = st.tabs(
        [
            "Overview & Charts",
            "Suspicious Logs",
            "Live Replay Demo",
            "Saved Alerts (SQLite)",
        ]
    )

    # TAB 1: OVERVIEW & CHARTS
    with tab_overview:
        if det_res is None or det_res.scored_windows.empty:
            st.warning("No scored windows available. Select a log source and click **Run Analysis**.")
        else:
            left, right = st.columns([1, 1.35])
            with left:
                st.plotly_chart(
                    build_risk_gauge(det_res.max_risk_score, det_res.overall_severity),
                    width="stretch",
                )
            with right:
                st.plotly_chart(
                    build_severity_breakdown(det_res.scored_windows),
                    width="stretch",
                )

            st.plotly_chart(
                build_anomaly_timeline(
                    det_res.scored_windows,
                    thresholds=params.get("thresholds"),
                ),
                width="stretch",
            )
            st.plotly_chart(
                build_level_stacked_bar(det_res.scored_windows),
                width="stretch",
            )

            with st.expander("View Scored Window Table & CSV Export", expanded=False):
                display_cols = [
                    "window_start",
                    "window_end",
                    "risk_score",
                    "severity",
                    "is_anomaly",
                    "log_count",
                    "warning_count",
                    "error_count",
                    "fatal_count",
                    "top_service",
                    "reason",
                ]
                win_view = det_res.scored_windows[display_cols].sort_values("risk_score", ascending=False)
                st.dataframe(win_view, width="stretch", hide_index=True)
                st.download_button(
                    "Download Scored Windows (CSV)",
                    data=win_view.to_csv(index=False).encode("utf-8"),
                    file_name=f"logiq_windows_{st.session_state['source_name']}.csv",
                    mime="text/csv",
                )

            if not auto_save:
                if st.button("Save Current Analysis Alerts to SQLite"):
                    try:
                        rid = save_analysis_run(
                            source_name=st.session_state["source_name"],
                            log_format=parse_res.detected_format,
                            total_logs=len(parse_res.df),
                            anomaly_windows=det_res.anomaly_windows,
                            max_risk_score=det_res.max_risk_score,
                            overall_severity=det_res.overall_severity,
                            contamination=params["contamination"],
                            window_minutes=params["window_minutes"],
                            db_path=cfg.paths.db_path,
                        )
                        added = save_alerts(
                            run_id=rid,
                            source_name=st.session_state["source_name"],
                            scored_windows=det_res.scored_windows,
                            db_path=cfg.paths.db_path,
                        )
                        st.success(f"Saved Run #{rid} ({added} new alert(s)).")
                    except DatabaseError as exc:
                        st.error(str(exc))

    # TAB 2: SUSPICIOUS LOGS
    with tab_suspicious:
        if det_res is None or det_res.suspicious_logs.empty:
            st.info("No suspicious logs were flagged for the current dataset.")
        else:
            sus_df = det_res.suspicious_logs.copy()
            f1, f2, f3, f4 = st.columns(4)
            sel_sev = f1.multiselect(
                "Window severity",
                options=list(VALID_SEVERITIES),
                default=list(VALID_SEVERITIES),
            )
            sel_lvl = f2.multiselect(
                "Log level",
                options=["INFO", "WARNING", "ERROR", "FATAL"],
                default=["WARNING", "ERROR", "FATAL"],
            )
            services = sorted(sus_df["service"].astype(str).unique().tolist())
            sel_svc = f3.multiselect("Service", options=services, default=services)
            keyword = f4.text_input("Search message / reason", value="").strip().lower()

            filtered = sus_df[
                sus_df["window_severity"].isin(sel_sev)
                & sus_df["level"].isin(sel_lvl)
                & sus_df["service"].isin(sel_svc)
            ]
            if keyword:
                mask = (
                    filtered["message"].astype(str).str.lower().str.contains(keyword, na=False)
                    | filtered["reason"].astype(str).str.lower().str.contains(keyword, na=False)
                )
                filtered = filtered[mask]

            st.write(f"Showing **{len(filtered):,}** of **{len(sus_df):,}** flagged suspicious log entries.")
            st.plotly_chart(build_service_error_chart(filtered), width="stretch")
            st.dataframe(filtered, width="stretch", hide_index=True)

            st.download_button(
                "Download Suspicious Logs (CSV)",
                data=filtered.to_csv(index=False).encode("utf-8"),
                file_name=f"logiq_suspicious_{st.session_state['source_name']}.csv",
                mime="text/csv",
            )

    # TAB 3: SIMULATED LIVE REPLAY DEMO
    with tab_replay:
        if parse_res is None or parse_res.df.empty:
            st.info("Load a log dataset first to run the simulated live replay.")
        else:
            full_logs = parse_res.df
            total_logs = len(full_logs)

            rc1, rc2, rc3, rc4, rc5 = st.columns([1.2, 1.2, 0.9, 0.9, 0.9])
            batch_size = rc1.slider("Logs per batch", min_value=25, max_value=400, value=150, step=25)
            delay_sec = rc2.slider("Step delay (sec)", min_value=0.1, max_value=2.0, value=0.4, step=0.1)

            if rc3.button("Start / Resume", width="stretch"):
                if st.session_state["replay_cursor"] >= total_logs:
                    st.session_state["replay_cursor"] = min(batch_size, total_logs)
                st.session_state["replay_running"] = True
            if rc4.button("Step +1 Batch", width="stretch"):
                st.session_state["replay_running"] = False
                st.session_state["replay_cursor"] = min(
                    total_logs, st.session_state["replay_cursor"] + batch_size
                )
            if rc5.button("Pause / Reset", width="stretch"):
                if st.session_state["replay_running"]:
                    st.session_state["replay_running"] = False
                else:
                    st.session_state["replay_cursor"] = min(batch_size, total_logs)

            cursor = max(1, min(total_logs, int(st.session_state["replay_cursor"] or batch_size)))
            st.session_state["replay_cursor"] = cursor
            st.progress(cursor / total_logs, text=f"Replayed {cursor:,} / {total_logs:,} chronological logs")

            slice_df = full_logs.iloc[:cursor].copy()
            replay_win = extract_window_features(
                slice_df, window_minutes=int(params.get("window_minutes", 5))
            )
            replay_det = detect_anomalies(
                replay_win,
                slice_df,
                contamination=float(params.get("contamination", 0.12)),
                n_estimators=int(params.get("n_estimators", 200)),
                use_scaler=bool(params.get("use_scaler", True)),
                random_state=cfg.random_state,
                window_minutes=int(params.get("window_minutes", 5)),
                thresholds=params.get("thresholds"),
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Windows Seen", f"{replay_det.total_windows}")
            m2.metric("Anomalies So Far", f"{replay_det.anomaly_windows}")
            m3.metric("Current Peak Risk", f"{replay_det.max_risk_score:.1f}")
            m4.metric("Current Severity", replay_det.overall_severity)

            st.plotly_chart(
                build_anomaly_timeline(
                    replay_det.scored_windows,
                    thresholds=params.get("thresholds"),
                    title="Simulated Live Replay — Risk Timeline",
                ),
                width="stretch",
                key="replay_timeline_chart",
            )

            st.subheader("Latest Suspicious Events in Stream")
            if replay_det.suspicious_logs.empty:
                st.caption("No suspicious events seen yet in this replay slice.")
            else:
                latest_sus = replay_det.suspicious_logs.sort_values("timestamp", ascending=False).head(15)
                st.dataframe(latest_sus, width="stretch", hide_index=True)

            # Advance one non-blocking tick per rerun so Pause/tab-switch stay responsive.
            if st.session_state["replay_running"]:
                if cursor < total_logs:
                    time.sleep(delay_sec)
                    st.session_state["replay_cursor"] = min(total_logs, cursor + batch_size)
                    st.rerun()
                else:
                    st.session_state["replay_running"] = False
                    st.success("Replay finished — reached end of log stream.")

    # TAB 4: SAVED ALERTS (SQLITE)
    with tab_alerts:
        st.subheader("Persisted Alert History (SQLite WAL)")
        try:
            af1, af2 = st.columns(2)
            sev_filter = af1.multiselect(
                "Filter by severity",
                options=list(VALID_SEVERITIES),
                default=list(VALID_SEVERITIES),
                key="db_sev_filter",
            )
            status_filter = af2.multiselect(
                "Filter by status",
                options=list(VALID_STATUSES),
                default=list(VALID_STATUSES),
                key="db_status_filter",
            )

            alerts_df = fetch_alerts(
                severities=sev_filter,
                statuses=status_filter,
                db_path=cfg.paths.db_path,
            )

            if alerts_df.empty:
                st.info("No saved alerts match the current filters.")
            else:
                st.dataframe(alerts_df, width="stretch", hide_index=True)
                st.download_button(
                    "Export Saved Alerts (CSV)",
                    data=alerts_df.to_csv(index=False).encode("utf-8"),
                    file_name="logiq_saved_alerts.csv",
                    mime="text/csv",
                )

                st.divider()
                st.markdown("#### Triage or Delete an Alert")
                t1, t2, t3, t4 = st.columns([1.2, 1.2, 0.9, 0.9])
                selected_id = int(
                    t1.selectbox("Alert ID", options=alerts_df["alert_id"].tolist())
                )
                new_status = t2.selectbox("New status", options=list(VALID_STATUSES))
                if t3.button("Update Status", width="stretch"):
                    if update_alert_status(selected_id, new_status, db_path=cfg.paths.db_path):
                        st.success(f"Alert #{selected_id} updated to '{new_status}'.")
                        st.rerun()
                if t4.button("Delete Alert", width="stretch"):
                    if delete_alert(selected_id, db_path=cfg.paths.db_path):
                        st.success(f"Deleted Alert #{selected_id}.")
                        st.rerun()

            st.divider()
            with st.expander("Recent Analysis Runs & History Cleanup", expanded=False):
                runs_df = fetch_runs(limit=20, db_path=cfg.paths.db_path)
                if runs_df.empty:
                    st.caption("No analysis runs stored yet.")
                else:
                    st.dataframe(runs_df, width="stretch", hide_index=True)

                confirm_clear = st.checkbox("Confirm clearing all alerts and analysis run history")
                if st.button("Clear Alert History", disabled=not confirm_clear):
                    removed = clear_alerts(clear_runs=True, db_path=cfg.paths.db_path)
                    st.success(f"Cleared {removed} alert(s) and all run history.")
                    st.rerun()
        except DatabaseError as exc:
            st.error(f"SQLite error: {exc}")


if __name__ == "__main__":
    main()

