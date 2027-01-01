"""Verify and export the pipeline's current run for scheduled refreshes."""

import argparse
import json
import logging
import re
import shutil
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

import pandas as pd

from .config import load_config, load_enrichment_config, load_ingestion_config
from .config.ingestion_settings import (
    INGESTION_MODES,
    SOURCES,
    IngestionMode,
    IngestionSettings,
)
from .ingest import _read_csv
from .pipeline import _CURRENT, _output_names, _write_json, run_pipeline
from .publication import REPORT_JSON, load_report
from .snapshots import _publish_directory, fingerprint
from .validation import validate_analysis_ready

DATASET = "marseille_analysis_ready.parquet"
METADATA = "metadata.json"
RAW = "raw"
RAW_FILES = {METADATA, *(f"{site}.csv" for site in SOURCES)}
PRIVATE_DATA = re.compile(
    rb"[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?<!\d)(?:\+33[ .-]?[1-9]|0[1-9])(?:[ .-]?\d{2}){4}(?!\d)"
    rb"|://[^/:\s]+:[^/\s]+@|bearer\s+\S+|(?:password|access_token|api[_-]?key|secret|authorization|signature|sessionid)[\"']?\s*[:=]",
    re.IGNORECASE,
)


def _raw_manifest(metadata: dict) -> dict:
    return {
        "version": 1,
        "status": "success",
        "run_id": metadata["run_id"],
        "ingestion_run_id": metadata["ingestion"]["run_id"],
        "dataset_fingerprint": metadata["dataset_fingerprint"],
        "mode": metadata["mode"],
        "excluded_sources": metadata["excluded_sources"],
        "sources": metadata["sources"],
    }


def _read_raw(
    metadata: dict, settings: IngestionSettings, directory: Path | None = None
) -> dict[str, bytes]:
    """Verify the original inputs at export or the portable copies at publication."""
    mode, ingestion = metadata["mode"], metadata["ingestion"]
    run_id = ingestion["run_id"]
    active = settings.active_sources(mode)
    if (
        mode not in INGESTION_MODES
        or UUID(run_id).hex != run_id
        or ingestion["mode"] != mode
        or set(metadata["sources"]) != set(active)
        or metadata["excluded_sources"] != list(settings.excluded_sources(mode))
    ):
        raise ValueError("Invalid ingestion identity or acquisition policy")

    if directory is not None:
        expected = {METADATA, *(f"{site}.csv" for site in active)}
        if (
            directory.is_symlink()
            or not directory.is_dir()
            or {p.name for p in directory.iterdir()} != expected
            or any(p.is_symlink() or not p.is_file() for p in directory.iterdir())
        ):
            raise ValueError("Missing or unexpected raw snapshot files")
        if _read_metadata(directory / METADATA) != _raw_manifest(metadata):
            raise ValueError("Raw manifest does not match the dataset metadata")
    elif any(info["mode"] == "live" for info in metadata["sources"].values()):
        path = settings.raw_dir / run_id / settings.manifest_name
        manifest = _read_metadata(path)
        if (
            not ingestion.get("manifest_path")
            or Path(ingestion["manifest_path"]) != path
            or path.resolve() != path
            or manifest["sources"] != metadata["sources"]
            or manifest["excluded_sources"] != metadata["excluded_sources"]
            or manifest["run_id"] != run_id
            or manifest["mode"] != mode
        ):
            raise ValueError("Ingestion manifest does not match this run")

    raw = {}
    for site in active:
        entry = metadata["sources"][site]
        policy = settings.scheduled[site] if mode == "scheduled" else mode
        name = f"{site}.csv"
        if policy == "live":
            path = settings.raw_dir / run_id / name
            snapshot = f"{run_id}:{site}"
        else:
            path = settings.frozen_paths[site]
            snapshot = f"frozen:{site}:{entry['fingerprint']}"
        if (
            entry["source"] != site
            or entry["status"] != "success"
            or entry["mode"] != policy
            or entry["run_id"] != run_id
            or entry["snapshot_id"] != snapshot
        ):
            raise ValueError(f"{site}: inconsistent snapshot provenance")
        if directory is not None:
            path = directory / name
        elif Path(entry["snapshot_path"]) != path or path.resolve() != path:
            raise ValueError(f"{site}: unexpected snapshot path")
        if not path.is_file():
            raise ValueError(f"{site}: missing raw snapshot")
        content = path.read_bytes()
        if fingerprint(content) != entry["fingerprint"]:
            raise ValueError(f"{site}: raw snapshot fingerprint mismatch")
        if PRIVATE_DATA.search(content):
            raise ValueError(
                f"{site}: possible contact details or credentials in raw snapshot"
            )
        if len(_read_csv(content, entry["csv_null"])) != entry["row_count"]:
            raise ValueError(f"{site}: raw snapshot row count mismatch")
        raw[name] = content
    if (
        sum(info["row_count"] for info in metadata["sources"].values())
        != metadata["row_counts"]["raw"]
    ):
        raise ValueError("Raw row count mismatch")
    return raw


def _read_pair(dataset: Path, metadata: dict) -> tuple[bytes, pd.DataFrame]:
    content = dataset.read_bytes()
    if metadata["dataset_fingerprint"] != fingerprint(content):
        raise ValueError("Dataset fingerprint does not match the metadata")
    frame = pd.read_parquet(BytesIO(content), engine="pyarrow")
    if frame.empty or metadata["row_counts"]["final"] != len(frame):
        raise ValueError("Dataset row count does not match a successful run")
    return content, frame


def _read_metadata(path: Path) -> dict:
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if metadata["version"] != 1 or metadata["status"] != "success":
        raise ValueError("Expected metadata for a successful pipeline run")
    return metadata


def _install_artifact(
    destination: Path,
    content: bytes,
    metadata: dict,
    raw: dict[str, bytes],
    report: dict | None = None,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    allowed = {DATASET, METADATA, RAW}
    if report is not None:
        allowed.add(REPORT_JSON)
    if destination.is_symlink() or (
        destination.exists() and {file.name for file in destination.iterdir()} - allowed
    ):
        raise ValueError("Destination must be reserved for publication files")
    previous_raw = destination / RAW
    if previous_raw.is_symlink() or (
        previous_raw.exists()
        and any(
            p.name not in RAW_FILES or p.is_symlink() or not p.is_file()
            for p in previous_raw.iterdir()
        )
    ):
        raise ValueError("Unexpected files in the raw publication directory")
    with TemporaryDirectory(prefix=".refresh-", dir=destination.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        (stage / DATASET).write_bytes(content)
        _write_json(stage / METADATA, metadata)
        (stage / RAW).mkdir()
        for name, payload in raw.items():
            (stage / RAW / name).write_bytes(payload)
        _write_json(stage / RAW / METADATA, _raw_manifest(metadata))
        if report is not None:
            _write_json(stage / REPORT_JSON, report)

        backup = destination.with_name(f".{destination.name}-{uuid4().hex}")
        if destination.exists():
            _publish_directory(destination, backup)
        try:
            _publish_directory(stage, destination)
        except BaseException:
            if backup.exists():
                _publish_directory(backup, destination)
            raise
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)


def export_current(config_path: Path, run_id: str, destination: Path) -> None:
    """Export the dataset and public provenance of exactly the completed run."""
    settings = load_ingestion_config(config_path)
    processed = settings.processed_dir
    pointer = json.loads((processed / _CURRENT).read_text(encoding="utf-8"))
    if (
        UUID(run_id).hex != run_id
        or pointer["version"] != 1
        or pointer["run_id"] != run_id
    ):
        raise ValueError("Current pointer does not identify the refresh run")
    dataset_name, metadata_name = _output_names(settings.config_path)
    directory = processed / "runs" / run_id
    dataset, metadata_file = directory / dataset_name, directory / metadata_name
    for key, file in (("dataset_path", dataset), ("metadata_path", metadata_file)):
        if (
            pointer[key] != file.relative_to(processed).as_posix()
            or file.resolve() != file
        ):
            raise ValueError(f"Unexpected {key} in current pointer")

    metadata = _read_metadata(metadata_file)
    if (
        metadata["run_id"] != run_id
        or metadata["dataset_path"] != pointer["dataset_path"]
    ):
        raise ValueError("Metadata does not identify the current dataset")
    content, _ = _read_pair(dataset, metadata)
    raw = _read_raw(metadata, settings)
    metadata["dataset_path"] = DATASET
    metadata["ingestion"].pop("manifest_path")
    for info in metadata["sources"].values():
        info.pop("snapshot_path")
    _install_artifact(destination, content, metadata, raw)


def _provenance(metadata: dict) -> tuple:
    excluded = set(metadata.get("excluded_sources", []))
    if excluded and metadata["mode"] != "scheduled":
        raise ValueError("Only scheduled runs can exclude sources")
    active = set(SOURCES) - excluded
    if (
        not active
        or not excluded.issubset(SOURCES)
        or active != set(metadata["sources"])
    ):
        raise ValueError(
            "Artifact sources do not match the recorded acquisition policy"
        )
    source_fields = ("mode", "acquired_on", "row_count", "fingerprint", "csv_null")
    return (
        metadata["mode"],
        sorted(excluded),
        metadata["row_counts"],
        metadata["cross_source_duplicate_candidates"],
        tuple(
            tuple(metadata["sources"][source][field] for field in source_fields)
            for source in sorted(active)
        ),
    )


def _verified_report(directory: Path, metadata: dict) -> dict:
    report = load_report(directory / METADATA, metadata)
    quality = report["monitoring"]
    if (
        report.get("blocking") is not False
        or report.get("status") not in ("ok", "warning")
        or report["status"] != quality.get("status")
        or quality.get("blocking_count") != 0
        or not quality["checks"]
        or any(c.get("severity") not in ("ok", "warning") for c in quality["checks"])
    ):
        raise ValueError("Monitoring did not authorize publication")
    if report.get("dataset_fingerprint") != metadata["dataset_fingerprint"]:
        raise ValueError("Missing or inconsistent monitoring fingerprint")
    return report


def _monitoring_results(report: dict) -> tuple[dict, dict]:
    """Compare verified outcomes independently of run identity and output paths."""
    quality = report["monitoring"].copy()
    drift = report["drift"].copy()
    for section, entries, field in (
        (quality, "checks", "name"),
        (drift, "results", "column"),
    ):
        for key in (
            "run_id",
            "execution_id",
            "checked_at",
            "generated_at",
            "html_path",
            "json_path",
        ):
            section.pop(key, None)
        section[entries] = sorted(
            section[entries], key=lambda item: (item.get("source") or "", item[field])
        )
    return quality, drift


def publish_artifact(
    artifact: Path, destination: Path, config_path: Path | None = None
) -> bool:
    """Install a verified artifact when data, provenance or monitoring changes."""
    metadata = _read_metadata(artifact / METADATA)
    if metadata["dataset_path"] != DATASET:
        raise ValueError("Artifact metadata must use the published dataset filename")
    content, frame = _read_pair(artifact / DATASET, metadata)
    validate_analysis_ready(
        frame, load_config(config_path), load_enrichment_config(config_path)
    )
    settings = load_ingestion_config(config_path)
    raw = _read_raw(metadata, settings, artifact / RAW)
    provenance = _provenance(metadata)
    report = _verified_report(artifact, metadata)
    if (destination / METADATA).is_file() and (destination / DATASET).is_file():
        existing = _read_metadata(destination / METADATA)
        if existing["dataset_path"] != DATASET:
            raise ValueError(
                "Published metadata must use the published dataset filename"
            )
        _, previous_frame = _read_pair(destination / DATASET, existing)
        if provenance == _provenance(existing) and frame.equals(previous_frame):
            try:
                _read_raw(existing, settings, destination / RAW)
                previous_report = _verified_report(destination, existing)
            except (OSError, TypeError, ValueError):
                pass  # Repair an incomplete legacy publication with the validated run.
            else:
                if _monitoring_results(report) == _monitoring_results(previous_report):
                    return False
    metadata["published_at"] = datetime.now(UTC).isoformat()
    _install_artifact(destination, content, metadata, raw, report)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--source", choices=("frozen", "scheduled"), default="frozen")
    prepare.add_argument("--config", type=Path)
    prepare.add_argument("--output", type=Path, required=True)
    publish = commands.add_parser("publish")
    publish.add_argument("--config", type=Path)
    publish.add_argument("--artifact", type=Path, required=True)
    publish.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config_path = load_ingestion_config(args.config).config_path
    if args.command == "prepare":
        mode: IngestionMode = args.source
        result = run_pipeline(mode, config_path=config_path)
        export_current(config_path, result.run_id, args.output)
    else:
        changed = publish_artifact(args.artifact, args.output, config_path)
        print("Prepared updated publication" if changed else "Publication is unchanged")


if __name__ == "__main__":
    main()
