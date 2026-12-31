"""Run the rental-market pipeline and publish a validated local dataset."""

import argparse
import json
import logging
import shutil
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd

from .cleaning import clean_listings
from .config import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    load_config,
    load_enrichment_config,
)
from .config.ingestion_settings import (
    INGESTION_MODES,
    IngestionMode,
    Source,
    _relative_path,
    load_ingestion_config,
)
from .config.integration_settings import load_integration_config
from .config.utils import _read_fields
from .features import build_enrichment_features
from .imputation import impute_missing_charges
from .ingest import ingest
from .integration import integrate_sources
from .raw_validation import validate_raw_batch
from .snapshots import SourceMetadata, _json_value, _publish_directory, fingerprint
from .validation import validate_analysis_ready

logger = logging.getLogger(__name__)
_CURRENT = "current.json"


class PipelineError(RuntimeError):
    """A pipeline stage failed before publication could complete."""

    def __init__(self, stage: str, message: str) -> None:
        self.stage = stage
        super().__init__(f"{stage}: {message}")


@dataclass(frozen=True)
class PipelineResult:
    """Validated data, diagnostics and the paths of its published version."""

    frame: pd.DataFrame
    dataset_path: Path
    metadata_path: Path
    current_path: Path
    run_id: str
    mode: IngestionMode
    row_counts: dict[str, int]
    source_metadata: dict[Source, SourceMetadata]
    duplicate_candidates: pd.DataFrame
    started_at: datetime
    finished_at: datetime


def _output_names(config_path: Path) -> tuple[str, str]:
    values = _read_fields(
        config_path, {"pipeline": ("output_filename", "metadata_filename")}
    )
    names = []
    for key, suffix in (
        ("output_filename", ".parquet"),
        ("metadata_filename", ".json"),
    ):
        path = _relative_path(values[key], key)
        if len(path.parts) != 1 or path.suffix.casefold() != suffix:
            raise ValueError(f"{key} must be a plain {suffix} filename")
        names.append(path.name)
    if names[0].casefold() == names[1].casefold():
        raise ValueError("Pipeline output filenames must be distinct")
    return names[0], names[1]


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_value) + "\n",
        encoding="utf-8",
    )
    json.loads(path.read_text(encoding="utf-8"))


def _publish(
    frame: pd.DataFrame,
    processed: Path,
    output_name: str,
    metadata_name: str,
    run_id: str,
    metadata: dict[str, object],
) -> tuple[Path, Path, Path, datetime]:
    """Commit a complete version by atomically replacing its public reference."""
    versions = processed / "runs"
    if versions.resolve() != versions:
        raise ValueError("Processed run directory must remain inside processed_dir")
    versions.mkdir(parents=True, exist_ok=True)
    destination = versions / run_id
    current = processed / _CURRENT
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Pipeline run already exists: {run_id}")
    dataset = destination / output_name
    metadata_path = destination / metadata_name
    with TemporaryDirectory(prefix=".pending-", dir=processed) as temporary:
        stage = Path(temporary) / "run"
        stage.mkdir()
        staged_dataset = stage / output_name
        frame.to_parquet(staged_dataset, engine="pyarrow", index=False)
        pd.testing.assert_frame_equal(
            pd.read_parquet(staged_dataset, engine="pyarrow"),
            frame.reset_index(drop=True),
        )
        finished = datetime.now(UTC)
        _write_json(
            stage / metadata_name,
            {
                **metadata,
                "status": "success",
                "finished_at": finished,
                "published_at": finished,
                "dataset_path": dataset.relative_to(processed).as_posix(),
                "dataset_fingerprint": fingerprint(staged_dataset.read_bytes()),
            },
        )
        pointer = Path(temporary) / _CURRENT
        _write_json(
            pointer,
            {
                "version": 1,
                "run_id": run_id,
                "dataset_path": dataset.relative_to(processed).as_posix(),
                "metadata_path": metadata_path.relative_to(processed).as_posix(),
            },
        )
        _publish_directory(stage, destination)
        try:
            pointer.replace(current)
        except OSError:
            shutil.rmtree(destination)
            raise
    return dataset, metadata_path, current, finished


def _stage(name: str) -> str:
    logger.info("Starting %s", name)
    return name


def run_pipeline(
    mode: IngestionMode = "frozen", *, config_path: Path | str | None = None
) -> PipelineResult:
    """Run existing acquisition, validation and transformation stages and publish their result."""
    started = datetime.now(UTC)
    run_id = uuid4().hex
    logger.info("Starting pipeline %s in %s mode", run_id, mode)
    stage = _stage("configuration")
    try:
        path = (
            (PROJECT_ROOT / config_path).resolve()
            if config_path is not None
            else DEFAULT_CONFIG_PATH
        )
        config = load_config(path)
        acquisition_settings = load_ingestion_config(path)
        integration_settings = load_integration_config(path)
        enrichment_settings = load_enrichment_config(path)
        output_name, metadata_name = _output_names(path)

        stage = _stage("ingestion")
        acquisition = ingest(mode=mode, settings=acquisition_settings)
        counts = {"raw": sum(map(len, acquisition.frames.values()))}
        logger.info(
            "Raw source rows: %s",
            {key: len(frame) for key, frame in acquisition.frames.items()},
        )

        stage = _stage("raw validation")
        validated = validate_raw_batch(
            acquisition.frames,
            metadata=acquisition.metadata,
            required_sources=acquisition_settings.active_sources(mode),
        )
        counts["raw_validated"] = sum(map(len, validated.values()))

        stage = _stage("integration")
        frame = integrate_sources(
            validated.get("bienici"),
            validated.get("pap"),
            validated.get("paruvendu"),
            integration_settings,
        )
        counts["integrated"] = len(frame)
        stage = _stage("cleaning")
        frame, candidates = clean_listings(frame, config)
        counts["cleaned"] = len(frame)
        stage = _stage("imputation")
        frame = impute_missing_charges(frame, enrichment_settings)
        counts["imputed"] = len(frame)
        stage = _stage("feature engineering")
        frame = build_enrichment_features(frame, enrichment_settings)
        counts["enriched"] = len(frame)
        stage = _stage("final validation")
        frame = validate_analysis_ready(
            frame, config=config, enrichment_settings=enrichment_settings
        )
        counts["final"] = len(frame)
        estimated = int(frame["charges_eur_estimated"].sum())
        logger.info(
            "Both validation gates passed. Stage rows: %s. Estimated charges: %d",
            counts,
            estimated,
        )

        stage = _stage("publication")
        dataset, metadata_path, current, finished = _publish(
            frame,
            acquisition_settings.processed_dir,
            output_name,
            metadata_name,
            run_id,
            {
                "version": 1,
                "run_id": run_id,
                "mode": mode,
                "started_at": started,
                "ingestion": {
                    "run_id": acquisition.run_id,
                    "mode": acquisition.mode,
                    "started_at": acquisition.started_at,
                    "finished_at": acquisition.finished_at,
                    "manifest_path": acquisition.manifest_path,
                },
                "excluded_sources": acquisition_settings.excluded_sources(mode),
                "sources": {
                    key: asdict(value) for key, value in acquisition.metadata.items()
                },
                "row_counts": counts,
                "cross_source_duplicate_candidates": len(candidates),
                "estimated_charges": estimated,
                "missing_charges": int(frame["charges_eur"].isna().sum()),
            },
        )
    except Exception as exc:
        logger.error(
            "Pipeline %s failed during %s (%s)", run_id, stage, type(exc).__name__
        )
        raise PipelineError(stage, str(exc)) from exc
    logger.info(
        "Published %s. Pipeline %s completed in %.2fs",
        dataset,
        run_id,
        (finished - started).total_seconds(),
    )
    return PipelineResult(
        frame,
        dataset,
        metadata_path,
        current,
        run_id,
        mode,
        counts,
        acquisition.metadata,
        candidates,
        started,
        finished,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Parse command-line options and return a process exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=INGESTION_MODES, default="frozen")
    parser.add_argument(
        "--config", type=Path, help="Absolute or project-relative TOML file"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        run_pipeline(mode=args.source, config_path=args.config)
    except PipelineError as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
