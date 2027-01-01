"""Typed configuration loader for LogIQ."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class PathsConfig:
    data_dir: Path
    raw_dir: Path
    processed_dir: Path
    samples_dir: Path
    db_path: Path
    models_dir: Path

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.raw_dir,
            self.processed_dir,
            self.samples_dir,
            self.db_path.parent,
            self.models_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@dataclass
class LogIQConfig:
    raw: dict[str, Any]
    patterns: dict[str, Any]
    paths: PathsConfig
    root_dir: Path = field(default=PROJECT_ROOT)

    @property
    def random_state(self) -> int:
        return int(self.raw.get("app", {}).get("random_state", 42))

    @property
    def ingestion(self) -> dict[str, Any]:
        return self.raw.get("ingestion", {})

    @property
    def features(self) -> dict[str, Any]:
        return self.raw.get("features", {})

    @property
    def ml(self) -> dict[str, Any]:
        return self.raw.get("ml", {})

    @property
    def scoring(self) -> dict[str, Any]:
        return self.raw.get("scoring", {})

    @property
    def masking_rules(self) -> list[dict[str, str]]:
        return self.patterns.get("masking_rules", [])

    @property
    def critical_keywords(self) -> list[str]:
        return [kw.lower() for kw in self.patterns.get("critical_keywords", [])]


def _resolve_path(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def load_config(
    config_path: Path | None = None,
    patterns_path: Path | None = None,
    root_dir: Path | None = None,
) -> LogIQConfig:
    """Load YAML configuration and pattern rules, resolving local paths."""
    base = (root_dir or PROJECT_ROOT).resolve()
    cfg_file = config_path or (base / "config" / "default_config.yaml")
    pat_file = patterns_path or (base / "config" / "log_patterns.yaml")

    with open(cfg_file, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f) or {}

    with open(pat_file, "r", encoding="utf-8") as f:
        raw_patterns = yaml.safe_load(f) or {}

    p = raw_cfg.get("paths", {})
    paths = PathsConfig(
        data_dir=_resolve_path(base, p.get("data_dir", "data")),
        raw_dir=_resolve_path(base, p.get("raw_dir", "data/raw")),
        processed_dir=_resolve_path(base, p.get("processed_dir", "data/processed")),
        samples_dir=_resolve_path(base, p.get("samples_dir", "data/samples")),
        db_path=_resolve_path(base, p.get("db_path", "data/logiq.db")),
        models_dir=_resolve_path(base, p.get("models_dir", "models/artifacts")),
    )
    paths.ensure_dirs()
    return LogIQConfig(raw=raw_cfg, patterns=raw_patterns, paths=paths, root_dir=base)

