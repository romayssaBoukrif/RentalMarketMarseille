"""Verify and export the pipeline's current run for scheduled refreshes."""

import argparse
import json
import logging
import shutil
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

import pandas as pd

from .config import load_config, load_enrichment_config, load_ingestion_config
from .config.ingestion_settings import SOURCES, IngestionMode
from .pipeline import _CURRENT, _output_names, _write_json, run_pipeline
from .publication import REPORT_JSON, load_report
from .snapshots import _publish_directory, fingerprint
from .validation import validate_analysis_ready

DATASET = "marseille_analysis_ready.parquet"
METADATA = "metadata.json"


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
    destination: Path, content: bytes, metadata: dict, report: dict | None = None
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    allowed = {DATASET, METADATA}
    if report is not None:
        allowed.add(REPORT_JSON)
    if destination.is_symlink() or (
        destination.exists() and {file.name for file in destination.iterdir()} - allowed
    ):
        raise ValueError("Destination must be reserved for publication files")
    with TemporaryDirectory(prefix=".refresh-", dir=destination.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        (stage / DATASET).write_bytes(content)
        _write_json(stage / METADATA, metadata)
        if report is not None:
            _write_json(stage / REPORT_JSON, report)

        backup = destination.with_name(f".{destination.name}-{uuid4().hex}")
        if destination.exists():
            _publish_directory(destination, backup)
        try:
            _publish_directory(stage, destination)
        except OSError:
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
    metadata["dataset_path"] = DATASET
    metadata["ingestion"].pop("manifest_path")
    for info in metadata["sources"].values():
        info.pop("snapshot_path")
    _install_artifact(destination, content, metadata)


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
    source_fields = ("mode", "acquired_on", "row_count", "fingerprint")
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
    if set(metadata["sources"]) != set(settings.active_sources(metadata["mode"])):
        raise ValueError(
            "Artifact is missing an active source or includes an excluded one"
        )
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
                previous_report = _verified_report(destination, existing)
            except (TypeError, ValueError):
                pass  # Repair an incomplete legacy publication with the validated run.
            else:
                if _monitoring_results(report) == _monitoring_results(previous_report):
                    return False
    metadata["published_at"] = datetime.now(UTC).isoformat()
    _install_artifact(destination, content, metadata, report)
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
