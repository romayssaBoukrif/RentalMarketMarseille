"""Distribution drift detection using Evidently (Wasserstein distance).

Drift is always non-blocking: warnings are reported for investigation while
freshness and completeness checks remain the gating checks.
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from evidently import Report
from evidently.metrics import ValueDrift

from .config import DEFAULT_CONFIG_PATH

DriftStatus = Literal[
    "ok",
    "warning",
    "insufficient_history",
    "skipped_frozen",
]


@dataclass(frozen=True)
class DriftSettings:
    """Configuration for per-source distribution drift checks."""

    method: str = "wasserstein"
    threshold: float = 0.1
    min_sample_size: int = 30
    columns: tuple[str, ...] = ("price_total_eur", "surface_m2", "price_per_m2")
    source_column: str = "source_site"
    html_report_path: str = "reports/monitoring.html"
    json_report_path: str = "reports/monitoring.json"


def load_drift_config(config_path: Path = DEFAULT_CONFIG_PATH) -> DriftSettings:
    """Load the ``[monitoring.drift]`` section from ``config.toml``."""
    with config_path.open("rb") as fh:
        raw = tomllib.load(fh)["monitoring"]["drift"]
    return DriftSettings(
        method=str(raw["method"]),
        threshold=float(raw["threshold"]),
        min_sample_size=int(raw["min_sample_size"]),
        columns=tuple(raw["columns"]),
        source_column=str(raw["source_column"]),
        html_report_path=str(raw["html_report_path"]),
        json_report_path=str(raw["json_report_path"]),
    )


@dataclass(frozen=True)
class ColumnDriftResult:
    """Compact drift outcome for one (source, column) pair."""

    source: str
    column: str
    method: str
    threshold: float
    status: DriftStatus
    drift_score: float | None
    drift_detected: bool
    reference_size: int
    current_size: int
    reference_date: str | None
    current_date: str | None
    message: str


@dataclass(frozen=True)
class DriftReport:
    """Aggregated non-blocking drift report across sources and variables."""

    generated_at: str
    method: str
    threshold: float
    status: Literal["ok", "warning", "insufficient_history"]
    results: tuple[ColumnDriftResult, ...]
    html_path: str | None = None
    json_path: str | None = None

    @property
    def warning_count(self) -> int:
        return sum(1 for r in self.results if r.status == "warning")

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "method": self.method,
            "threshold": self.threshold,
            "blocking": False,
            "status": self.status,
            "warning_count": self.warning_count,
            "results": [asdict(r) for r in self.results],
            "html_path": self.html_path,
            "json_path": self.json_path,
        }


def run_drift_analysis(
    current_df: pd.DataFrame,
    reference_df: pd.DataFrame | None,
    *,
    current_metadata: dict[str, Any] | None = None,
    reference_metadata: dict[str, Any] | None = None,
    authorized_frozen_sources: frozenset[str] = frozenset({"pap"}),
    settings: DriftSettings | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    write_reports: bool = True,
    now: datetime | None = None,
) -> DriftReport:
    """Compare current vs reference distributions per source using Wasserstein distance."""
    cfg = settings or load_drift_config(config_path)
    ts = (now or datetime.now(UTC)).astimezone(UTC).isoformat()

    cur_sources_meta = (current_metadata or {}).get("sources") or {}
    ref_sources_meta = (reference_metadata or {}).get("sources") or {}

    results: list[ColumnDriftResult] = []
    all_ref_frames: list[pd.DataFrame] = []
    all_cur_frames: list[pd.DataFrame] = []

    # Compare each portal against its own history, including in the HTML report.
    excluded = set((current_metadata or {}).get("excluded_sources", ()))
    if excluded:
        current_df = current_df[~current_df[cfg.source_column].isin(excluded)]
    if reference_df is None or len(reference_df) == 0:
        for col in cfg.columns:
            results.append(
                ColumnDriftResult(
                    source="all",
                    column=col,
                    method=cfg.method,
                    threshold=cfg.threshold,
                    status="insufficient_history",
                    drift_score=None,
                    drift_detected=False,
                    reference_size=0,
                    current_size=len(current_df),
                    reference_date=None,
                    current_date=None,
                    message="No reference snapshot available; cannot claim drift-free.",
                )
            )
    else:
        reference_excluded = set((reference_metadata or {}).get("excluded_sources", ()))
        sources = sorted(set(current_df[cfg.source_column].dropna().astype(str)))
        for source in sources:
            cur_meta = cur_sources_meta.get(source) or {}
            ref_meta = ref_sources_meta.get(source) or {}
            cur_date = cur_meta.get("acquired_on")
            ref_date = ref_meta.get("acquired_on")
            cur_mode = str(cur_meta.get("mode") or "")

            cur_sub = current_df[current_df[cfg.source_column] == source]
            ref_sub = reference_df[reference_df[cfg.source_column] == source]
            if source in reference_excluded:
                ref_sub = ref_sub.iloc[:0]
                ref_date = None

            if cur_mode == "frozen" and source in authorized_frozen_sources:
                for col in cfg.columns:
                    results.append(
                        ColumnDriftResult(
                            source=source,
                            column=col,
                            method=cfg.method,
                            threshold=cfg.threshold,
                            status="skipped_frozen",
                            drift_score=None,
                            drift_detected=False,
                            reference_size=len(ref_sub),
                            current_size=len(cur_sub),
                            reference_date=ref_date,
                            current_date=cur_date,
                            message=(
                                f"Source '{source}' is authorized frozen; "
                                "drift check skipped (not drift-free)."
                            ),
                        )
                    )
                continue

            if len(ref_sub) < cfg.min_sample_size or len(cur_sub) < cfg.min_sample_size:
                for col in cfg.columns:
                    results.append(
                        ColumnDriftResult(
                            source=source,
                            column=col,
                            method=cfg.method,
                            threshold=cfg.threshold,
                            status="insufficient_history",
                            drift_score=None,
                            drift_detected=False,
                            reference_size=len(ref_sub),
                            current_size=len(cur_sub),
                            reference_date=ref_date,
                            current_date=cur_date,
                            message=(
                                f"Insufficient sample for '{source}' "
                                f"(ref={len(ref_sub)}, cur={len(cur_sub)}, "
                                f"min={cfg.min_sample_size}); not drift-free."
                            ),
                        )
                    )
                continue

            all_ref_frames.append(ref_sub)
            all_cur_frames.append(cur_sub)

            for col in cfg.columns:
                if col not in cur_sub.columns or col not in ref_sub.columns:
                    continue
                report = Report(
                    metrics=[
                        ValueDrift(
                            column=col,
                            method=cfg.method,
                            threshold=cfg.threshold,
                        )
                    ]
                )
                snapshot = report.run(
                    reference_data=ref_sub[[col]].astype(float),
                    current_data=cur_sub[[col]].astype(float),
                )
                metric_entry = snapshot.dict()["metrics"][0]
                score = float(metric_entry["value"])
                detected = score > cfg.threshold
                status: DriftStatus = "warning" if detected else "ok"
                results.append(
                    ColumnDriftResult(
                        source=source,
                        column=col,
                        method=cfg.method,
                        threshold=cfg.threshold,
                        status=status,
                        drift_score=round(score, 6),
                        drift_detected=detected,
                        reference_size=len(ref_sub),
                        current_size=len(cur_sub),
                        reference_date=ref_date,
                        current_date=cur_date,
                        message=(
                            f"[{source}] {col}: {cfg.method}={score:.4f} "
                            f"(threshold={cfg.threshold}) -> {status}."
                        ),
                    )
                )

    html_out: str | None = None
    json_out: str | None = None

    if write_reports:
        html_path = Path(cfg.html_report_path)
        json_path = Path(cfg.json_report_path)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.parent.mkdir(parents=True, exist_ok=True)

        if all_ref_frames and all_cur_frames:
            combined_ref = pd.concat(all_ref_frames, ignore_index=True)
            combined_cur = pd.concat(all_cur_frames, ignore_index=True)
            metrics = [
                ValueDrift(column=col, method=cfg.method, threshold=cfg.threshold)
                for col in cfg.columns
                if col in combined_ref.columns and col in combined_cur.columns
            ]
            full_report = Report(metrics=metrics)
            snapshot = full_report.run(
                reference_data=combined_ref[list(cfg.columns)].astype(float),
                current_data=combined_cur[list(cfg.columns)].astype(float),
            )
            snapshot.save_html(str(html_path))
            html_out = html_path.as_posix()

        json_out = json_path.as_posix()

    if any(r.status == "warning" for r in results):
        overall: Literal["ok", "warning", "insufficient_history"] = "warning"
    elif all(r.status in {"insufficient_history", "skipped_frozen"} for r in results):
        overall = "insufficient_history"
    else:
        overall = "ok"

    drift_report = DriftReport(
        generated_at=ts,
        method=cfg.method,
        threshold=cfg.threshold,
        status=overall,
        results=tuple(results),
        html_path=html_out,
        json_path=json_out,
    )

    if write_reports and json_out is not None:
        Path(json_out).write_text(
            json.dumps(drift_report.to_dict(), indent=2),
            encoding="utf-8",
        )

    return drift_report
