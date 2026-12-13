"""Verify and export the pipeline's current run for scheduled refreshes."""

import argparse
import json
import logging
import shutil
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

import pandas as pd

from .config import load_config, load_enrichment_config, load_ingestion_config
from .config.ingestion_settings import SOURCES, IngestionMode
from .pipeline import _CURRENT, _output_names, _write_json, run_pipeline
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


def _install_pair(destination: Path, content: bytes, metadata: dict) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() or (
        destination.exists()
        and {file.name for file in destination.iterdir()} - {DATASET, METADATA}
    ):
        raise ValueError("Destination must be reserved for the two published files")
    with TemporaryDirectory(prefix=".refresh-", dir=destination.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        (stage / DATASET).write_bytes(content)
        _write_json(stage / METADATA, metadata)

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
    for source in SOURCES:
        metadata["sources"][source].pop("snapshot_path")
    _install_pair(destination, content, metadata)


def _provenance(metadata: dict) -> tuple:
    source_fields = ("mode", "acquired_on", "row_count", "fingerprint")
    return (
        metadata["row_counts"],
        metadata["cross_source_duplicate_candidates"],
        tuple(
            tuple(metadata["sources"][source][field] for field in source_fields)
            for source in SOURCES
        ),
    )


def publish_artifact(
    artifact: Path, destination: Path, config_path: Path | None = None
) -> bool:
    """Install a verified artifact when the data or meaningful provenance changes."""
    metadata = _read_metadata(artifact / METADATA)
    if metadata["dataset_path"] != DATASET:
        raise ValueError("Artifact metadata must use the published dataset filename")
    content, frame = _read_pair(artifact / DATASET, metadata)
    validate_analysis_ready(
        frame, load_config(config_path), load_enrichment_config(config_path)
    )
    provenance = _provenance(metadata)
    if (destination / METADATA).is_file() and (destination / DATASET).is_file():
        existing = _read_metadata(destination / METADATA)
        if existing["dataset_path"] != DATASET:
            raise ValueError(
                "Published metadata must use the published dataset filename"
            )
        _, previous_frame = _read_pair(destination / DATASET, existing)
        if provenance == _provenance(existing) and frame.equals(previous_frame):
            return False
    _install_pair(destination, content, metadata)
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
