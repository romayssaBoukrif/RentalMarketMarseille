"""Fingerprint and publish complete raw ingestion runs."""

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import pandas as pd

from .config.ingestion_settings import (
    IngestionMode,
    IngestionSettings,
    Source,
    SourceMode,
)


@dataclass(frozen=True)
class SourceMetadata:
    """Provenance for one successfully acquired dataset."""

    source: Source
    mode: SourceMode
    status: str
    row_count: int
    acquired_on: date | None
    acquisition_started_at: datetime | None
    acquisition_finished_at: datetime | None
    fingerprint: str
    snapshot_id: str
    run_id: str
    snapshot_path: Path
    original_run_id: str | None = None
    csv_null: str | None = None


def fingerprint(content: bytes) -> str:
    """Return the SHA-256 digest of the bytes used to store a dataset."""
    return hashlib.sha256(content).hexdigest()


def serialize_frame(frame: pd.DataFrame) -> tuple[bytes, str]:
    """Serialize rows and columns in order with an unambiguous CSV null marker."""
    null = "__RENTALMARKET_NULL__"
    while frame.isin([null]).any().any():
        null += "_"
    content = frame.to_csv(
        index=False, lineterminator="\n", quoting=csv.QUOTE_ALL, na_rep=null
    )
    return content.encode("utf-8"), null


def _json_value(value: object) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported manifest value {type(value).__name__}")


def _publish_directory(stage: Path, destination: Path) -> None:
    # Windows file scanners can briefly hold a new file open without delete sharing.
    for delay in (0.05, 0.15, 0.5):
        try:
            stage.rename(destination)
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            sleep(delay)
        else:
            return
    stage.rename(destination)


def publish_run(
    settings: IngestionSettings,
    run_id: str,
    mode: IngestionMode,
    started_at: datetime,
    finished_at: datetime,
    metadata: dict[Source, SourceMetadata],
    contents: dict[Source, bytes],
) -> Path:
    """Publish a complete manifest and live CSVs together by renaming a staging directory."""
    raw_dir = settings.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    destination = raw_dir / run_id
    lock = raw_dir / f".{run_id}.lock"
    with lock.open("xb"):
        pass
    try:
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Snapshot already exists for run {run_id}")
        with TemporaryDirectory(prefix=".pending-", dir=raw_dir) as temporary:
            stage = Path(temporary) / run_id
            stage.mkdir()
            for source, content in contents.items():
                (stage / f"{source}.csv").write_bytes(content)
            manifest = {
                "version": 1,
                "status": "success",
                "run_id": run_id,
                "mode": mode,
                "started_at": started_at,
                "finished_at": finished_at,
                "excluded_sources": settings.excluded_sources(mode),
                "sources": {source: asdict(item) for source, item in metadata.items()},
            }
            (stage / settings.manifest_name).write_text(
                json.dumps(manifest, default=_json_value, indent=2, ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )
            _publish_directory(stage, destination)
    finally:
        lock.unlink()
    return destination / settings.manifest_name
