"""CLI runner for data quality monitoring and Evidently drift checks."""

from __future__ import annotations

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path

import pandas as pd

from .config import DEFAULT_CONFIG_PATH
from .drift import DriftSettings, load_drift_config, run_drift_analysis
from .monitoring import run_monitoring_checks
from .publication import REPORT_JSON
from .snapshots import fingerprint

DATASET = "marseille_analysis_ready.parquet"
METADATA = "metadata.json"
REPORT_HTML = "monitoring.html"


def _verified_frame(path: Path, metadata: dict) -> pd.DataFrame:
    content = path.read_bytes()
    if metadata.get("dataset_fingerprint") != fingerprint(content):
        raise ValueError("Monitoring artifact fingerprint mismatch")
    return pd.read_parquet(BytesIO(content), engine="pyarrow")


def run_cli(
    artifact_dir: Path,
    output_dir: Path,
    *,
    reference_dir: Path | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> int:
    """Run monitoring and drift checks on an artifact directory.

    Returns 0 when checks pass or only produce warnings (including drift warnings).
    Returns 1 only when one or more blocking monitoring checks fail.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((artifact_dir / METADATA).read_text(encoding="utf-8"))
    current_df = _verified_frame(artifact_dir / DATASET, metadata)

    reference_df: pd.DataFrame | None = None
    reference_metadata: dict | None = None
    if reference_dir is not None:
        ref_data = reference_dir / DATASET
        ref_meta = reference_dir / METADATA
        if ref_data.is_file() and ref_meta.is_file():
            reference_metadata = json.loads(ref_meta.read_text(encoding="utf-8"))
            try:
                reference_df = _verified_frame(ref_data, reference_metadata)
            except ValueError:
                print(
                    "Reference dataset could not be verified. History unavailable.",
                    file=sys.stderr,
                )
                reference_metadata = None

    monitoring_report = run_monitoring_checks(
        metadata,
        frame=current_df,
        config_path=config_path,
    )

    base_drift = load_drift_config(config_path)
    drift_settings = DriftSettings(
        method=base_drift.method,
        threshold=base_drift.threshold,
        min_sample_size=base_drift.min_sample_size,
        columns=base_drift.columns,
        source_column=base_drift.source_column,
        html_report_path=str(output_dir / REPORT_HTML),
        json_report_path=str(output_dir / REPORT_JSON),
    )
    drift_report = run_drift_analysis(
        current_df,
        reference_df,
        current_metadata=metadata,
        reference_metadata=reference_metadata,
        settings=drift_settings,
        config_path=config_path,
        write_reports=True,
    )

    combined = {
        "run_id": monitoring_report.run_id,
        "dataset_fingerprint": metadata.get("dataset_fingerprint"),
        "status": monitoring_report.status,
        "blocking": len(monitoring_report.blocking_failures) > 0,
        "monitoring": monitoring_report.to_dict(),
        "drift": drift_report.to_dict(),
    }
    (output_dir / REPORT_JSON).write_text(
        json.dumps(combined, indent=2),
        encoding="utf-8",
    )

    print(
        f"Monitoring status={monitoring_report.status} "
        f"(blocking={len(monitoring_report.blocking_failures)}, "
        f"warnings={len(monitoring_report.warnings)}) | "
        f"Drift status={drift_report.status} (warnings={drift_report.warning_count})"
    )
    return 1 if monitoring_report.blocking_failures else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    sys.exit(
        run_cli(
            args.artifact,
            args.output,
            reference_dir=args.reference,
            config_path=args.config,
        )
    )


if __name__ == "__main__":
    main()
