"""Freshness and completeness monitoring checks for validated datasets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from .config import DEFAULT_CONFIG_PATH, MonitoringSettings, load_monitoring_config

Severity = Literal["ok", "warning", "blocking"]


@dataclass(frozen=True)
class CheckResult:
    """Outcome of a single monitoring check."""

    name: str
    category: Literal["freshness", "completeness"]
    severity: Severity
    message: str
    source: str | None = None
    value: float | int | str | None = None
    threshold: float | int | str | None = None


@dataclass(frozen=True)
class MonitoringReport:
    """Aggregated monitoring check results."""

    checked_at: str
    run_id: str | None
    status: Literal["ok", "warning", "failure"]
    checks: tuple[CheckResult, ...]

    @property
    def blocking_failures(self) -> tuple[CheckResult, ...]:
        return tuple(c for c in self.checks if c.severity == "blocking")

    @property
    def warnings(self) -> tuple[CheckResult, ...]:
        return tuple(c for c in self.checks if c.severity == "warning")

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked_at": self.checked_at,
            "run_id": self.run_id,
            "status": self.status,
            "blocking_count": len(self.blocking_failures),
            "warning_count": len(self.warnings),
            "checks": [asdict(c) for c in self.checks],
        }


def _parse_utc_date(raw: str | None) -> date | None:
    """Parse an ISO date or datetime string into a UTC ``date``."""
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        if "T" in text:
            dt = datetime.fromisoformat(text)
            return dt.astimezone(UTC).date() if dt.tzinfo else dt.date()
        return date.fromisoformat(text)
    except ValueError:
        return None


def _resolve_now(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(UTC)
    if now.tzinfo is None:
        return now.replace(tzinfo=UTC)
    return now.astimezone(UTC)


def _required_sources(metadata: dict[str, Any], settings: MonitoringSettings):
    excluded = (
        metadata.get("excluded_sources", ())
        if metadata.get("mode") == "scheduled"
        else ()
    )
    return tuple(
        source for source in settings.required_sources if source not in excluded
    )


def check_freshness(
    metadata: dict[str, Any],
    settings: MonitoringSettings,
    *,
    now: datetime | None = None,
) -> list[CheckResult]:
    """Check per-source freshness using actual ``acquired_on`` (UTC).

    Never treats ``published_at`` or pipeline processing time as fresh.
    Authorized frozen sources and unknown dates are reported explicitly.
    """
    current_date = _resolve_now(now).date()
    sources = metadata.get("sources") or {}
    results: list[CheckResult] = []

    for source in _required_sources(metadata, settings):
        info = sources.get(source)
        if not isinstance(info, dict):
            results.append(
                CheckResult(
                    name=f"freshness:{source}",
                    category="freshness",
                    severity="blocking",
                    source=source,
                    message=f"Source '{source}' is missing from metadata.",
                )
            )
            continue

        mode = str(info.get("mode") or "unknown")
        acquired = _parse_utc_date(info.get("acquired_on"))

        if acquired is None:
            if mode == "frozen" and source in settings.authorized_frozen_sources:
                results.append(
                    CheckResult(
                        name=f"freshness:{source}",
                        category="freshness",
                        severity="warning",
                        source=source,
                        value=None,
                        message=(
                            f"Source '{source}' is authorized frozen with unknown "
                            "acquired_on; not counted as fresh."
                        ),
                    )
                )
            elif mode == "frozen":
                results.append(
                    CheckResult(
                        name=f"freshness:{source}",
                        category="freshness",
                        severity="warning",
                        source=source,
                        value=None,
                        message=(
                            f"Source '{source}' is frozen with unknown acquired_on; "
                            "not counted as fresh."
                        ),
                    )
                )
            else:
                results.append(
                    CheckResult(
                        name=f"freshness:{source}",
                        category="freshness",
                        severity="blocking",
                        source=source,
                        value=None,
                        message=f"Source '{source}' ({mode}) has missing or invalid acquired_on.",
                    )
                )
            continue

        age_days = (current_date - acquired).days
        if age_days < 0:
            results.append(
                CheckResult(
                    name=f"freshness:{source}",
                    category="freshness",
                    severity="blocking",
                    source=source,
                    value=age_days,
                    message=f"Source '{source}' acquired_on ({acquired}) is in the future.",
                )
            )
        elif age_days > settings.max_age_days:
            severity: Severity = (
                "warning"
                if mode == "frozen" and source in settings.authorized_frozen_sources
                else "blocking"
            )
            results.append(
                CheckResult(
                    name=f"freshness:{source}",
                    category="freshness",
                    severity=severity,
                    source=source,
                    value=age_days,
                    threshold=settings.max_age_days,
                    message=(
                        f"Source '{source}' ({mode}) acquired_on {acquired} is "
                        f"{age_days}d old (max {settings.max_age_days}d)."
                    ),
                )
            )
        elif age_days > settings.warn_age_days:
            results.append(
                CheckResult(
                    name=f"freshness:{source}",
                    category="freshness",
                    severity="warning",
                    source=source,
                    value=age_days,
                    threshold=settings.warn_age_days,
                    message=(
                        f"Source '{source}' ({mode}) acquired_on {acquired} is "
                        f"{age_days}d old (warn {settings.warn_age_days}d)."
                    ),
                )
            )
        else:
            results.append(
                CheckResult(
                    name=f"freshness:{source}",
                    category="freshness",
                    severity="ok",
                    source=source,
                    value=age_days,
                    threshold=settings.max_age_days,
                    message=f"Source '{source}' ({mode}) is fresh ({age_days}d old).",
                )
            )

    return results


def check_completeness(
    metadata: dict[str, Any],
    settings: MonitoringSettings,
    frame: pd.DataFrame | None = None,
) -> list[CheckResult]:
    """Check source presence, row counts, drop rates, duplicates, and missingness."""
    sources = metadata.get("sources") or {}
    row_counts = metadata.get("row_counts") or {}
    results: list[CheckResult] = []

    # 1. Required source presence & minimum per-source rows
    for source in _required_sources(metadata, settings):
        info = sources.get(source)
        if not isinstance(info, dict):
            results.append(
                CheckResult(
                    name=f"completeness:source_present:{source}",
                    category="completeness",
                    severity="blocking",
                    source=source,
                    message=f"Required source '{source}' is absent.",
                )
            )
            continue

        count = int(info.get("row_count") or 0)
        min_rows = settings.min_source_rows.get(source, 1)
        if count < min_rows:
            results.append(
                CheckResult(
                    name=f"completeness:source_rows:{source}",
                    category="completeness",
                    severity="blocking",
                    source=source,
                    value=count,
                    threshold=min_rows,
                    message=f"Source '{source}' has {count} rows (min {min_rows}).",
                )
            )
        else:
            results.append(
                CheckResult(
                    name=f"completeness:source_rows:{source}",
                    category="completeness",
                    severity="ok",
                    source=source,
                    value=count,
                    threshold=min_rows,
                    message=f"Source '{source}' has {count} rows (min {min_rows}).",
                )
            )

    # 2. Total final rows & drop rate
    raw_rows = int(row_counts.get("raw") or 0)
    final_rows = int(row_counts.get("final") or 0)

    if final_rows < settings.min_final_rows:
        results.append(
            CheckResult(
                name="completeness:final_rows",
                category="completeness",
                severity="blocking",
                value=final_rows,
                threshold=settings.min_final_rows,
                message=f"Final row count {final_rows} is below {settings.min_final_rows}.",
            )
        )
    else:
        results.append(
            CheckResult(
                name="completeness:final_rows",
                category="completeness",
                severity="ok",
                value=final_rows,
                threshold=settings.min_final_rows,
                message=f"Final row count is {final_rows} (min {settings.min_final_rows}).",
            )
        )

    if raw_rows > 0:
        drop_rate = max(0.0, (raw_rows - final_rows) / raw_rows)
        if drop_rate > settings.max_drop_rate:
            sev: Severity = "blocking"
        elif drop_rate > settings.warn_drop_rate:
            sev = "warning"
        else:
            sev = "ok"
        results.append(
            CheckResult(
                name="completeness:drop_rate",
                category="completeness",
                severity=sev,
                value=round(drop_rate, 4),
                threshold=settings.max_drop_rate,
                message=f"Pipeline drop rate is {drop_rate:.1%} ({raw_rows} -> {final_rows}).",
            )
        )

        # 3. Cross-source duplicate candidate rate
        dup_candidates = int(metadata.get("cross_source_duplicate_candidates") or 0)
        dup_rate = dup_candidates / raw_rows
        results.append(
            CheckResult(
                name="completeness:duplicate_candidates",
                category="completeness",
                severity="warning"
                if dup_rate > settings.max_duplicate_candidate_rate
                else "ok",
                value=round(dup_rate, 4),
                threshold=settings.max_duplicate_candidate_rate,
                message=(
                    f"Cross-source duplicate candidates: {dup_candidates} "
                    f"({dup_rate:.1%} of raw)."
                ),
            )
        )

    # 4. Estimated charges coverage
    if final_rows > 0 and "estimated_charges" in metadata:
        estimated = int(metadata.get("estimated_charges") or 0)
        est_rate = estimated / final_rows
        results.append(
            CheckResult(
                name="completeness:estimated_charges",
                category="completeness",
                severity="warning"
                if est_rate > settings.max_estimated_charges_rate
                else "ok",
                value=round(est_rate, 4),
                threshold=settings.max_estimated_charges_rate,
                message=f"Estimated charges: {estimated}/{final_rows} ({est_rate:.1%}).",
            )
        )

    # 5. Optional DataFrame missingness on key columns
    if frame is not None and len(frame) > 0:
        for col in settings.key_columns:
            if col not in frame.columns:
                results.append(
                    CheckResult(
                        name=f"completeness:column:{col}",
                        category="completeness",
                        severity="blocking",
                        value=None,
                        message=f"Key column '{col}' is missing from dataset.",
                    )
                )
                continue
            miss_rate = float(frame[col].isna().mean())
            results.append(
                CheckResult(
                    name=f"completeness:missingness:{col}",
                    category="completeness",
                    severity="blocking"
                    if miss_rate > settings.max_missing_rate
                    else "ok",
                    value=round(miss_rate, 4),
                    threshold=settings.max_missing_rate,
                    message=f"Column '{col}' missing rate is {miss_rate:.1%}.",
                )
            )

    return results


def run_monitoring_checks(
    metadata: dict[str, Any],
    frame: pd.DataFrame | None = None,
    *,
    settings: MonitoringSettings | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    now: datetime | None = None,
) -> MonitoringReport:
    """Run all freshness and completeness checks and return a ``MonitoringReport``."""
    cfg = settings or load_monitoring_config(config_path)
    checked_at = _resolve_now(now).isoformat()
    checks = tuple(
        check_freshness(metadata, cfg, now=now)
        + check_completeness(metadata, cfg, frame=frame)
    )
    if any(c.severity == "blocking" for c in checks):
        status: Literal["ok", "warning", "failure"] = "failure"
    elif any(c.severity == "warning" for c in checks):
        status = "warning"
    else:
        status = "ok"

    return MonitoringReport(
        checked_at=checked_at,
        run_id=metadata.get("run_id"),
        status=status,
        checks=checks,
    )
