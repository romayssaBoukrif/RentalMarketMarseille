"""Acquire all active source frames and record their provenance."""

import csv
import io
import json
import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd

from .config import load_bienici_config, load_pap_config, load_paruvendu_config
from .config.ingestion_settings import (
    INGESTION_MODES,
    SOURCES,
    IngestionMode,
    IngestionSettings,
    Source,
    load_ingestion_config,
)
from .snapshots import SourceMetadata, fingerprint, publish_run, serialize_frame
from .sources.bienici import fetch_bienici
from .sources.pap import fetch_pap
from .sources.paruvendu import fetch_paruvendu

logger = logging.getLogger(__name__)
_IDENTIFIERS = ("id", "listing_id", "zipcode")


class IngestionError(RuntimeError):
    """A complete ingestion batch could not be acquired or published."""


@dataclass(frozen=True)
class IngestionResult:
    """Source frames and provenance for a single execution."""

    frames: dict[Source, pd.DataFrame]
    metadata: dict[Source, SourceMetadata]
    run_id: str
    mode: IngestionMode
    started_at: datetime
    finished_at: datetime
    manifest_path: Path | None


def _read_csv(content: bytes, null: str | None) -> pd.DataFrame:
    # Pandas can silently infer an index from rows wider than the header.
    # Validate widths separately and parse the exact bytes that were fingerprinted.
    text = content.decode("utf-8-sig")
    if "\x00" in text:
        raise ValueError("CSV contains a NUL byte")
    rows = csv.reader(io.StringIO(text, newline=""), strict=True)
    header = next(rows, [])
    if (
        not header
        or any(not name.strip() for name in header)
        or len(set(header)) != len(header)
    ):
        raise ValueError("CSV needs a non-empty, unique header")
    for row in rows:
        if row and len(row) != len(header):
            raise ValueError(
                f"CSV has an inconsistent record width at line {rows.line_num}"
            )
    frame = pd.read_csv(
        io.BytesIO(content),
        encoding="utf-8-sig",
        dtype={column: "string" for column in _IDENTIFIERS if column in header},
        keep_default_na=null is None,
        na_values=[null] if null is not None else None,
    )
    if frame.empty:
        raise ValueError("CSV contains no data rows")
    return frame


def _timestamp(value: str | None) -> datetime | None:
    if value is None:
        return None
    result = datetime.fromisoformat(value)
    if result.utcoffset() is None:
        raise ValueError("Acquisition timestamp must be timezone aware")
    return result.astimezone(UTC)


def load_frozen(
    source: Source,
    path: Path,
    *,
    acquired_on: date | None = None,
    run_id: str | None = None,
    manifest_path: Path | None = None,
) -> tuple[pd.DataFrame, SourceMetadata]:
    """Read a reference CSV or replay an archived CSV with its original manifest."""
    try:
        path = path.resolve()
        content = path.read_bytes()
        digest = fingerprint(content)
        snapshot_id = f"frozen:{source}:{digest}"
        origin_id = null = started = finished = None
        if manifest_path is not None:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            entry = manifest["sources"][source]
            if (
                manifest["version"] != 1
                or manifest["status"] != "success"
                or entry["status"] != "success"
                or entry["source"] != source
                or entry["fingerprint"] != digest
            ):
                raise ValueError(
                    "Manifest does not describe this completed source snapshot"
                )
            snapshot_id = entry["snapshot_id"]
            origin_id = entry["original_run_id"] or entry["run_id"]
            acquired_on = (
                date.fromisoformat(entry["acquired_on"])
                if entry["acquired_on"]
                else None
            )
            started = _timestamp(entry["acquisition_started_at"])
            finished = _timestamp(entry["acquisition_finished_at"])
            null = entry["csv_null"]
        frame = _read_csv(content, null)
        if manifest_path is not None and entry["row_count"] != len(frame):
            raise ValueError("Snapshot row count does not match the manifest")
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
        raise IngestionError(
            f"{source}: could not load frozen CSV {path}. {exc}"
        ) from exc
    metadata = SourceMetadata(
        source,
        "frozen",
        "success",
        len(frame),
        acquired_on,
        started,
        finished,
        digest,
        snapshot_id,
        run_id or uuid4().hex,
        path,
        origin_id,
        null,
    )
    return frame, metadata


def _acquire_live(
    source: Source, settings: IngestionSettings, run_id: str
) -> tuple[pd.DataFrame, SourceMetadata, bytes]:
    loader, collector = {
        "bienici": (load_bienici_config, fetch_bienici),
        "pap": (load_pap_config, fetch_pap),
        "paruvendu": (load_paruvendu_config, fetch_paruvendu),
    }[source]
    started = datetime.now(UTC)
    try:
        source_settings = loader(settings.config_path)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise IngestionError(
            f"{source}: collector configuration failed: {exc}"
        ) from exc
    try:
        frame = collector(source_settings)
    except (RuntimeError, ValueError, TypeError, OSError) as exc:
        detail = next(iter(str(exc).splitlines()), type(exc).__name__)
        raise IngestionError(
            f"{source}: live acquisition failed ({type(exc).__name__}): {detail}"
        ) from exc
    finished = datetime.now(UTC)
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise IngestionError(f"{source}: collector returned no usable DataFrame")
    try:
        content, null = serialize_frame(frame)
    except (ValueError, TypeError, OSError) as exc:
        raise IngestionError(f"{source}: snapshot serialization failed") from exc
    metadata = SourceMetadata(
        source,
        "live",
        "success",
        len(frame),
        started.date(),
        started,
        finished,
        fingerprint(content),
        f"{run_id}:{source}",
        run_id,
        settings.raw_dir / run_id / f"{source}.csv",
        csv_null=null,
    )
    return frame, metadata, content


def ingest(
    mode: IngestionMode | None = None, *, settings: IngestionSettings | None = None
) -> IngestionResult:
    """Acquire all active sources and publish only complete batches."""
    started = datetime.now(UTC)
    run_id = uuid4().hex
    try:
        try:
            settings = settings if settings is not None else load_ingestion_config()
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise IngestionError(f"Invalid ingestion configuration: {exc}") from exc
        mode = settings.default_mode if mode is None else mode
        if mode not in INGESTION_MODES:
            raise IngestionError(f"Unknown ingestion mode {mode!r}")
        logger.info("Starting ingestion %s in %s mode", run_id, mode)
        plan = (
            settings.scheduled if mode == "scheduled" else dict.fromkeys(SOURCES, mode)
        )
        active = settings.active_sources(mode)
        live = [source for source in active if plan[source] == "live"]
        unauthorized = [source for source in live if not settings.live_allowed[source]]
        if unauthorized:
            raise IngestionError(
                f"Live acquisition is unauthorized for {', '.join(unauthorized)}"
            )

        frames: dict[Source, pd.DataFrame] = {}
        metadata: dict[Source, SourceMetadata] = {}
        contents: dict[Source, bytes] = {}
        for source in active:
            logger.info("Acquiring %s in %s mode", source, plan[source])
            if plan[source] == "live":
                frames[source], metadata[source], contents[source] = _acquire_live(
                    source, settings, run_id
                )
            else:
                frames[source], metadata[source] = load_frozen(
                    source,
                    settings.frozen_paths[source],
                    acquired_on=settings.frozen_acquired_on.get(source),
                    run_id=run_id,
                )
            logger.info("Acquired %s with %d rows", source, metadata[source].row_count)
        finished = datetime.now(UTC)
        manifest_path = None
        if contents:
            try:
                manifest_path = publish_run(
                    settings, run_id, mode, started, finished, metadata, contents
                )
            except (OSError, ValueError, TypeError) as exc:
                raise IngestionError(
                    f"Snapshot publication failed for run {run_id}"
                ) from exc
            logger.info("Published snapshot run %s at %s", run_id, manifest_path.parent)
    except IngestionError as exc:
        logger.error("Ingestion %s failed: %s", run_id, exc)
        raise
    logger.info("Completed ingestion %s", run_id)
    return IngestionResult(
        frames, metadata, run_id, mode, started, finished, manifest_path
    )
