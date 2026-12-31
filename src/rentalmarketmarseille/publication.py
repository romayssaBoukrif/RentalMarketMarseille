"""Read the diagnostics belonging to one validated publication."""

import json
from datetime import UTC, datetime
from pathlib import Path

REPORT_JSON = "monitoring.json"


def utc_timestamp(value: str | None) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value)
        return stamp.astimezone(UTC) if stamp.tzinfo else stamp.replace(tzinfo=UTC)
    except ValueError:
        return None


def load_report(metadata_path: Path, metadata: dict) -> dict:
    path = metadata_path.with_name(REPORT_JSON)
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError("No monitoring report is available for this dataset.") from exc
    except (OSError, ValueError) as exc:
        raise ValueError("The monitoring report is unreadable or invalid.") from exc

    if not isinstance(report, dict):
        raise TypeError("Invalid monitoring report.")
    quality = report.get("monitoring")
    drift = report.get("drift")
    if not isinstance(quality, dict) or not isinstance(drift, dict):
        raise TypeError("Invalid monitoring or drift section.")
    if quality.get("status") not in ("ok", "warning", "failure") or not isinstance(
        drift.get("status"), str
    ):
        raise ValueError("Invalid monitoring report status.")
    run_id = metadata.get("run_id")
    if not run_id or report.get("run_id") != run_id or quality.get("run_id") != run_id:
        raise ValueError("Monitoring report run ID does not match the active dataset.")

    if report.get("dataset_fingerprint") is not None and report[
        "dataset_fingerprint"
    ] != metadata.get("dataset_fingerprint"):
        raise ValueError("Monitoring report dataset fingerprint mismatch.")

    # Publication may follow the checks in the refresh workflow.
    finished = utc_timestamp(
        metadata.get("finished_at") or metadata.get("published_at")
    )
    for stamp in (quality.get("checked_at"), drift.get("generated_at")):
        generated = utc_timestamp(stamp)
        if not generated:
            raise ValueError("Invalid monitoring report timestamp.")
        if finished and generated < finished:
            raise ValueError("Outdated report. Checks predate the active dataset.")

    for entries, field in (
        (quality.get("checks"), "name"),
        (drift.get("results"), "column"),
    ):
        if not isinstance(entries, list) or not all(
            isinstance(item, dict)
            and isinstance(item.get(field), str)
            and isinstance(item.get("source", ""), str | None)
            for item in entries
        ):
            raise ValueError("Invalid monitoring checks or drift results.")
    return report
