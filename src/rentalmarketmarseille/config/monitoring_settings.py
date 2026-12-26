"""Settings for dataset freshness and completeness monitoring."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from .shared import DEFAULT_CONFIG_PATH


@dataclass(frozen=True)
class MonitoringSettings:
    """Thresholds and rules for monitoring checks."""

    required_sources: tuple[str, ...]
    authorized_frozen_sources: frozenset[str]
    max_age_days: int
    warn_age_days: int
    min_final_rows: int
    min_source_rows: dict[str, int]
    max_drop_rate: float
    warn_drop_rate: float
    max_duplicate_candidate_rate: float
    max_estimated_charges_rate: float
    max_missing_rate: float
    key_columns: tuple[str, ...]


def load_monitoring_config(
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> MonitoringSettings:
    """Load the ``[monitoring]`` section from ``config.toml``."""
    with config_path.open("rb") as fh:
        raw = tomllib.load(fh)["monitoring"]
    return MonitoringSettings(
        required_sources=tuple(raw["required_sources"]),
        authorized_frozen_sources=frozenset(raw["authorized_frozen_sources"]),
        max_age_days=int(raw["max_age_days"]),
        warn_age_days=int(raw["warn_age_days"]),
        min_final_rows=int(raw["min_final_rows"]),
        min_source_rows={k: int(v) for k, v in raw["min_source_rows"].items()},
        max_drop_rate=float(raw["max_drop_rate"]),
        warn_drop_rate=float(raw["warn_drop_rate"]),
        max_duplicate_candidate_rate=float(raw["max_duplicate_candidate_rate"]),
        max_estimated_charges_rate=float(raw["max_estimated_charges_rate"]),
        max_missing_rate=float(raw["max_missing_rate"]),
        key_columns=tuple(raw["key_columns"]),
    )
