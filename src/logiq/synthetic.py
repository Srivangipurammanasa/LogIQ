"""Deterministic synthetic log generator for LogIQ.

Generates chronological generic application/system logs and BGL-format logs
containing both normal operations and realistic injected failure scenarios.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

Scenario = Literal[
    "normal",
    "memory_leak",
    "disk_io_failure",
    "auth_burst",
    "service_crash",
    "mixed",
]

VALID_SCENARIOS: tuple[str, ...] = (
    "normal",
    "memory_leak",
    "disk_io_failure",
    "auth_burst",
    "service_crash",
    "mixed",
)

SERVICES = ("api-gateway", "auth-service", "worker-node", "storage-engine", "db-proxy", "scheduler")
BGL_NODES = (
    "R02-M1-N0-C:J12-U11",
    "R02-M1-N4-C:J04-U01",
    "R04-M0-N8-C:J09-U11",
    "R10-M1-N2-C:J15-U01",
)
BGL_COMPONENTS = ("KERNEL", "APP", "DISCOVERY", "MMCS", "LINKCARD")
USERS = ("alice", "bob", "charlie", "svc_backup", "svc_metrics", "admin")

_NORMAL_TEMPLATES: list[tuple[str, str, str]] = [
    ("INFO", "api-gateway", "GET /api/v1/health status=200 latency={lat}ms client=10.0.{sub}.{host}"),
    ("INFO", "api-gateway", "POST /api/v1/orders status=201 latency={lat}ms req_id={req}"),
    ("INFO", "auth-service", "User {user} authenticated successfully from 10.1.{sub}.{host}"),
    ("INFO", "auth-service", "Token refreshed for session {req}"),
    ("INFO", "worker-node", "Completed job batch_{batch} in {lat}ms items={items}"),
    ("INFO", "storage-engine", "Checkpoint flushed blocks={items} size={size}MB"),
    ("INFO", "db-proxy", "Query executed in {lat}ms pool_active={pool}/20"),
    ("INFO", "scheduler", "Heartbeat received from worker-{pool} uptime={uptime}s"),
    ("WARNING", "api-gateway", "Slow response detected latency={slow_lat}ms route=/api/v1/reports"),
    ("WARNING", "db-proxy", "Connection pool utilization high active={high_pool}/20"),
    ("WARNING", "worker-node", "Retrying transient network call attempt=1/3 req_id={req}"),
    ("ERROR", "api-gateway", "Upstream timeout for request {req} after 5000ms"),
]

_BGL_NORMAL_MESSAGES = (
    "instruction cache parity error corrected",
    "generating core.{core}",
    "double-hummer alignment exceptions",
    "data TLB error interrupt",
    "ciod: generated {items} core files for program job_{batch}",
    "auxiliary processor heartbeat ok node_temp={temp}C",
)


def _validate_inputs(n_lines: int, scenario: str) -> None:
    if not isinstance(n_lines, int) or n_lines < 1:
        raise ValueError(f"n_lines must be a positive integer, got {n_lines!r}.")
    if scenario not in VALID_SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}. Choose from {VALID_SCENARIOS}.")


def _format_generic(ts: datetime, level: str, service: str, message: str) -> str:
    """Format a line in LogIQ's canonical generic format: TS | LEVEL | service | message."""
    return f"{ts.strftime('%Y-%m-%d %H:%M:%S')} | {level} | {service} | {message}"


def _format_bgl(
    ts: datetime,
    alert_tag: str,
    node: str,
    component: str,
    level: str,
    message: str,
) -> str:
    """Format a line compatible with the Loghub Blue Gene/L (BGL) log layout."""
    epoch = int(ts.timestamp())
    date_part = ts.strftime("%Y.%m.%d")
    dt_part = ts.strftime("%Y-%m-%d-%H.%M.%S.%f")
    return f"{alert_tag} {epoch} {date_part} {node} {dt_part} {node} RAS {component} {level} {message}"


def _normal_entry(rng: random.Random) -> tuple[str, str, str]:
    weights = [12, 10, 10, 8, 10, 8, 10, 10, 3, 2, 2, 1]
    level, service, template = rng.choices(_NORMAL_TEMPLATES, weights=weights, k=1)[0]
    msg = template.format(
        lat=rng.randint(12, 180),
        slow_lat=rng.randint(450, 1600),
        sub=rng.randint(1, 30),
        host=rng.randint(2, 250),
        req=f"{rng.getrandbits(32):08x}",
        user=rng.choice(USERS),
        batch=rng.randint(100, 999),
        items=rng.randint(5, 250),
        size=rng.randint(8, 256),
        pool=rng.randint(1, 12),
        high_pool=rng.randint(16, 19),
        uptime=rng.randint(1000, 95000),
    )
    return level, service, msg


def _scenario_entry(rng: random.Random, scenario: str, progress: float) -> tuple[str, str, str]:
    """Generate a single failure-scenario log entry scaled by episode progress [0, 1]."""
    if scenario == "normal":
        return _normal_entry(rng)

    if scenario == "memory_leak":
        mem_pct = min(99, int(68 + progress * 31))
        if progress < 0.35:
            return (
                "WARNING",
                "worker-node",
                f"Heap usage climbing usage={mem_pct}% gc_pause_ms={rng.randint(220, 700)}",
            )
        if progress < 0.75:
            return (
                "ERROR",
                "worker-node",
                f"GC overhead limit exceeded heap_usage={mem_pct}% alloc_mb={rng.randint(512, 2048)}",
            )
        return (
            "FATAL",
            "worker-node",
            f"Out of memory: Java heap exhausted usage={mem_pct}% OOM killer invoked pid={rng.randint(1200, 9900)}",
        )

    if scenario == "disk_io_failure":
        disk_lat = int(200 + progress * 4800)
        if progress < 0.30:
            return (
                "WARNING",
                "storage-engine",
                f"High disk write latency device=/dev/nvme0n1 latency={disk_lat}ms queue={rng.randint(32, 128)}",
            )
        if progress < 0.75:
            return (
                "ERROR",
                "storage-engine",
                f"Disk I/O timeout writing block blk_{rng.randint(10000, 99999)} device=/dev/nvme0n1 latency={disk_lat}ms",
            )
        return (
            "FATAL",
            "storage-engine",
            f"Disk full or data corruption detected device=/dev/nvme0n1 sector=0x{rng.getrandbits(24):06x} error=EIO",
        )

    if scenario == "auth_burst":
        attacker_ip = f"203.0.113.{rng.choice([17, 42, 88])}"
        target_user = rng.choice(("admin", "root", "svc_backup"))
        if progress < 0.80:
            return (
                "ERROR",
                "auth-service",
                f"Failed login attempt user={target_user} src_ip={attacker_ip} reason=invalid_password",
            )
        return (
            "FATAL",
            "auth-service",
            f"Brute-force threshold exceeded user={target_user} src_ip={attacker_ip} account_locked=true",
        )

    # service_crash
    svc = "api-gateway" if rng.random() < 0.65 else "db-proxy"
    if progress < 0.35:
        return (
            "ERROR",
            svc,
            f"Unhandled exception in request handler code=500 req_id={rng.getrandbits(32):08x} timeout=true",
        )
    if progress < 0.70:
        return (
            "ERROR",
            svc,
            f"Health check failure consecutive_misses={rng.randint(3, 8)} endpoint=/api/v1/health",
        )
    return (
        "FATAL",
        svc,
        f"Service crash detected: segfault at 0x{rng.getrandbits(32):08x} entering crash loop restart_count={rng.randint(4, 15)}",
    )


def generate_logs(
    n_lines: int = 2400,
    scenario: Scenario = "mixed",
    seed: int = 42,
    start_time: datetime | None = None,
    duration_minutes: int = 180,
) -> list[str]:
    """Generate chronological generic-format logs for a chosen scenario.

    In ``mixed`` mode, roughly 80-85% of the timeline consists of normal traffic
    with four distinct injected failure episodes (memory leak, auth burst,
    disk I/O failure, and service crash) so anomaly detection can clearly
    separate abnormal time windows from healthy baseline activity.
    """
    _validate_inputs(n_lines, scenario)
    rng = random.Random(seed)
    base_time = start_time or datetime(2026, 10, 15, 8, 0, 0)
    total_seconds = max(duration_minutes * 60, n_lines)

    # Evenly distribute timestamps with slight jitter, then sort chronologically.
    step = total_seconds / n_lines
    timestamps = sorted(
        base_time + timedelta(seconds=max(0.0, i * step + rng.uniform(-step * 0.3, step * 0.3)))
        for i in range(n_lines)
    )

    lines: list[str] = []
    if scenario == "mixed":
        # Four separated failure windows placed across the 3-hour timeline.
        episodes = [
            (0.18, 0.24, "memory_leak"),
            (0.41, 0.46, "auth_burst"),
            (0.63, 0.69, "disk_io_failure"),
            (0.84, 0.90, "service_crash"),
        ]
        for idx, ts in enumerate(timestamps):
            frac = idx / max(n_lines - 1, 1)
            active = None
            for start_f, end_f, ep_name in episodes:
                if start_f <= frac <= end_f:
                    active = (ep_name, (frac - start_f) / max(end_f - start_f, 1e-6))
                    break

            if active and rng.random() < 0.72:
                level, service, message = _scenario_entry(rng, active[0], active[1])
            else:
                level, service, message = _normal_entry(rng)
            lines.append(_format_generic(ts, level, service, message))
    else:
        for idx, ts in enumerate(timestamps):
            progress = idx / max(n_lines - 1, 1)
            # Keep a small normal baseline in pure failure scenarios for realism.
            if scenario != "normal" and rng.random() < 0.20:
                level, service, message = _normal_entry(rng)
            else:
                level, service, message = _scenario_entry(rng, scenario, progress)
            lines.append(_format_generic(ts, level, service, message))

    return lines


def generate_bgl_sample(
    n_lines: int = 1200,
    seed: int = 42,
    start_time: datetime | None = None,
    duration_minutes: int = 180,
) -> list[str]:
    """Generate a compact BGL-format log sample with normal and alert entries."""
    _validate_inputs(n_lines, "mixed")
    rng = random.Random(seed + 100)
    base_time = start_time or datetime(2026, 10, 15, 8, 0, 0)
    total_seconds = max(duration_minutes * 60, n_lines)
    step = total_seconds / n_lines

    timestamps = sorted(
        base_time + timedelta(seconds=max(0.0, i * step + rng.uniform(-step * 0.25, step * 0.25)))
        for i in range(n_lines)
    )

    alert_windows = [
        (0.22, 0.28, "KERNDTLB", "KERNEL", "ERROR", "data TLB error uncorrectable parity fault"),
        (0.54, 0.60, "APPREAD", "APP", "ERROR", "ciod: Error reading message prefix on CioStream socket timeout"),
        (0.80, 0.87, "KERNSTOR", "KERNEL", "FATAL", "machine check interrupt: kernel panic disk I/O failure"),
    ]

    lines: list[str] = []
    for idx, ts in enumerate(timestamps):
        frac = idx / max(n_lines - 1, 1)
        node = rng.choice(BGL_NODES)

        matched = None
        for start_f, end_f, tag, comp, lvl, msg in alert_windows:
            if start_f <= frac <= end_f:
                matched = (tag, comp, lvl, msg)
                break

        if matched and rng.random() < 0.70:
            tag, comp, lvl, msg = matched
            if lvl == "ERROR" and rng.random() < 0.20:
                lvl = "WARNING"
            lines.append(_format_bgl(ts, tag, node, comp, lvl, msg))
        else:
            comp = rng.choice(BGL_COMPONENTS)
            lvl = rng.choices(("INFO", "WARNING"), weights=(92, 8), k=1)[0]
            msg = rng.choice(_BGL_NORMAL_MESSAGES).format(
                core=rng.randint(100, 9999),
                items=rng.randint(1, 32),
                batch=rng.randint(1000, 9999),
                temp=rng.randint(38, 62),
            )
            lines.append(_format_bgl(ts, "-", node, comp, lvl, msg))

    return lines


def save_sample_files(output_dir: Path | None = None, seed: int = 42) -> tuple[Path, Path]:
    """Generate and save bundled MVP sample files under ``data/samples/``."""
    target_dir = output_dir or (Path(__file__).resolve().parents[2] / "data" / "samples")
    target_dir.mkdir(parents=True, exist_ok=True)

    mixed_path = target_dir / "synthetic_mixed.log"
    bgl_path = target_dir / "bgl_sample.log"

    mixed_lines = generate_logs(n_lines=2400, scenario="mixed", seed=seed, duration_minutes=180)
    bgl_lines = generate_bgl_sample(n_lines=1200, seed=seed, duration_minutes=180)

    mixed_path.write_text("\n".join(mixed_lines) + "\n", encoding="utf-8")
    bgl_path.write_text("\n".join(bgl_lines) + "\n", encoding="utf-8")
    return mixed_path, bgl_path


if __name__ == "__main__":
    mixed, bgl = save_sample_files()
    print(f"Generated: {mixed}")
    print(f"Generated: {bgl}")

