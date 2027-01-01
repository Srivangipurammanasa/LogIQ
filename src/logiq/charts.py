"""Reusable Plotly visualization builders for the LogIQ Streamlit dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

SEVERITY_COLORS = {
    "Low": "#22C55E",
    "Medium": "#F59E0B",
    "High": "#F97316",
    "Critical": "#EF4444",
}

LEVEL_COLORS = {
    "INFO": "#38BDF8",
    "WARNING": "#F59E0B",
    "ERROR": "#F97316",
    "FATAL": "#EF4444",
}

_PLOT_LAYOUT_DEFAULTS = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(17,24,39,0.55)",
    margin=dict(l=40, r=24, t=48, b=40),
    font=dict(family="Inter, Segoe UI, sans-serif", size=12),
)


def _empty_figure(title: str, message: str = "No data available yet.") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color="#9CA3AF"),
    )
    fig.update_layout(
        title=title,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=300,
        **_PLOT_LAYOUT_DEFAULTS,
    )
    return fig


def build_risk_gauge(risk_score: float, severity: str) -> go.Figure:
    """Build a 0-100 radial gauge colored by severity bands."""
    clamped = max(0.0, min(100.0, float(risk_score)))
    bar_color = SEVERITY_COLORS.get(severity, "#38BDF8")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=clamped,
            number=dict(suffix=" / 100", font=dict(size=30, color="#F9FAFB")),
            title=dict(text=f"Peak System Risk ({severity})", font=dict(size=15, color="#E5E7EB")),
            gauge=dict(
                axis=dict(range=[0, 100], tickwidth=1, tickcolor="#9CA3AF"),
                bar=dict(color=bar_color, thickness=0.28),
                bgcolor="rgba(31,41,55,0.6)",
                borderwidth=1,
                bordercolor="#374151",
                steps=[
                    dict(range=[0, 40], color="rgba(34,197,94,0.22)"),
                    dict(range=[40, 65], color="rgba(245,158,11,0.22)"),
                    dict(range=[65, 85], color="rgba(249,115,22,0.25)"),
                    dict(range=[85, 100], color="rgba(239,68,68,0.30)"),
                ],
                threshold=dict(
                    line=dict(color="#F9FAFB", width=2),
                    thickness=0.8,
                    value=clamped,
                ),
            ),
        )
    )
    fig.update_layout(height=290, **_PLOT_LAYOUT_DEFAULTS)
    return fig


def build_anomaly_timeline(
    scored_windows: pd.DataFrame,
    thresholds: dict[str, float] | None = None,
    title: str = "System Risk Score & Detected Anomalies Over Time",
) -> go.Figure:
    """Plot risk score timeline with severity threshold guides and anomaly markers."""
    if scored_windows is None or scored_windows.empty:
        return _empty_figure(title, "Run an analysis to view the risk timeline.")

    df = scored_windows.sort_values("window_start").copy()
    th = thresholds or {"medium": 40.0, "high": 65.0, "critical": 85.0}

    hover_text = [
        (
            f"<b>{row.window_start}</b><br>"
            f"Risk Score: <b>{row.risk_score:.1f}</b> ({row.severity})<br>"
            f"Logs: {int(row.log_count)} | Error: {int(row.error_count)} | Fatal: {int(row.fatal_count)}<br>"
            f"Top Service: {row.top_service}<br>"
            f"Reason: {row.reason}"
        )
        for row in df.itertuples()
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["window_start"],
            y=df["risk_score"],
            mode="lines+markers",
            name="Risk Score",
            line=dict(color="#38BDF8", width=2.5),
            marker=dict(size=6, color="#38BDF8"),
            fill="tozeroy",
            fillcolor="rgba(56,189,248,0.12)",
            text=hover_text,
            hovertemplate="%{text}<extra></extra>",
        )
    )

    anoms = df[df["is_anomaly"].astype(bool)]
    if not anoms.empty:
        anom_hover = [
            (
                f"<b>ANOMALY: {row.window_start}</b><br>"
                f"Risk Score: <b>{row.risk_score:.1f}</b> ({row.severity})<br>"
                f"Error: {int(row.error_count)} | Fatal: {int(row.fatal_count)}<br>"
                f"Reason: {row.reason}"
            )
            for row in anoms.itertuples()
        ]
        fig.add_trace(
            go.Scatter(
                x=anoms["window_start"],
                y=anoms["risk_score"],
                mode="markers",
                name="Anomaly Window",
                marker=dict(size=12, color="#EF4444", symbol="diamond", line=dict(color="#FFFFFF", width=1.2)),
                text=anom_hover,
                hovertemplate="%{text}<extra></extra>",
            )
        )

    for label, color in (("medium", "#F59E0B"), ("high", "#F97316"), ("critical", "#EF4444")):
        y_val = th.get(label)
        if y_val is not None:
            fig.add_hline(
                y=y_val,
                line_dash="dot",
                line_color=color,
                opacity=0.65,
                annotation_text=label.title(),
                annotation_position="right",
                annotation_font=dict(color=color, size=10),
            )

    fig.update_layout(
        title=title,
        xaxis_title="Window Start",
        yaxis_title="Risk Score (0–100)",
        yaxis=dict(range=[0, 105]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=370,
        hovermode="closest",
        **_PLOT_LAYOUT_DEFAULTS,
    )
    return fig


def build_level_stacked_bar(scored_windows: pd.DataFrame) -> go.Figure:
    """Stacked bar chart of INFO, WARNING, ERROR, and FATAL log counts per window."""
    title = "Log Volume by Severity Level"
    if scored_windows is None or scored_windows.empty:
        return _empty_figure(title)

    df = scored_windows.sort_values("window_start")
    fig = go.Figure()
    for col, label in (
        ("info_count", "INFO"),
        ("warning_count", "WARNING"),
        ("error_count", "ERROR"),
        ("fatal_count", "FATAL"),
    ):
        if col in df.columns:
            fig.add_trace(
                go.Bar(
                    x=df["window_start"],
                    y=df[col],
                    name=label,
                    marker_color=LEVEL_COLORS[label],
                )
            )

    fig.update_layout(
        title=title,
        barmode="stack",
        xaxis_title="Window Start",
        yaxis_title="Log Count",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=330,
        **_PLOT_LAYOUT_DEFAULTS,
    )
    return fig


def build_severity_breakdown(scored_windows: pd.DataFrame) -> go.Figure:
    """Bar chart summarizing how many windows fall into each severity tier."""
    title = "Time Windows by Risk Severity"
    if scored_windows is None or scored_windows.empty:
        return _empty_figure(title)

    counts = scored_windows["severity"].value_counts()
    order = ["Low", "Medium", "High", "Critical"]
    values = [int(counts.get(k, 0)) for k in order]
    colors = [SEVERITY_COLORS[k] for k in order]

    fig = go.Figure(
        go.Bar(
            x=order,
            y=values,
            marker_color=colors,
            text=values,
            textposition="outside",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Severity Tier",
        yaxis_title="Window Count",
        height=290,
        **_PLOT_LAYOUT_DEFAULTS,
    )
    return fig


def build_service_error_chart(suspicious_logs: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart ranking services by suspicious log volume."""
    title = "Top Services by Suspicious Events"
    if suspicious_logs is None or suspicious_logs.empty:
        return _empty_figure(title, "No suspicious events flagged.")

    top_services = suspicious_logs["service"].value_counts().head(10).sort_values(ascending=True)
    fig = go.Figure(
        go.Bar(
            x=top_services.values,
            y=top_services.index,
            orientation="h",
            marker_color="#F97316",
            text=top_services.values,
            textposition="outside",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Suspicious Log Count",
        yaxis_title="Service",
        height=300,
        **_PLOT_LAYOUT_DEFAULTS,
    )
    return fig

