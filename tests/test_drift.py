"""Unit tests for Evidently Wasserstein drift detection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rentalmarketmarseille.drift import DriftSettings, run_drift_analysis


def _make_df(n: int, *, rent_shift: float = 0.0, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "source_site": ["bienici"] * n + ["pap"] * 20,
            "price_total_eur": np.concatenate(
                [rng.normal(900 + rent_shift, 120, n), rng.normal(850, 100, 20)]
            ),
            "surface_m2": np.concatenate(
                [rng.normal(45, 10, n), rng.normal(42, 8, 20)]
            ),
            "price_per_m2": np.concatenate(
                [rng.normal(20, 3, n), rng.normal(20, 2, 20)]
            ),
        }
    )


def _settings(tmp_path: Path, **overrides: object) -> DriftSettings:
    defaults: dict[str, object] = {
        "method": "wasserstein",
        "threshold": 0.1,
        "min_sample_size": 30,
        "columns": ("price_total_eur", "surface_m2", "price_per_m2"),
        "source_column": "source_site",
        "html_report_path": str(tmp_path / "monitoring.html"),
        "json_report_path": str(tmp_path / "monitoring.json"),
    }
    defaults.update(overrides)
    return DriftSettings(**defaults)  # type: ignore[arg-type]


def _meta() -> dict[str, object]:
    return {
        "sources": {
            "bienici": {"mode": "live", "acquired_on": "2026-12-25"},
            "pap": {"mode": "frozen", "acquired_on": None},
        }
    }


def test_drift_no_reference_is_insufficient_history(tmp_path: Path) -> None:
    report = run_drift_analysis(
        _make_df(50),
        None,
        settings=_settings(tmp_path),
        write_reports=False,
    )
    assert report.status == "insufficient_history"
    assert all(r.status == "insufficient_history" for r in report.results)
    assert report.to_dict()["blocking"] is False


def test_drift_small_sample_is_insufficient_history(tmp_path: Path) -> None:
    df = _make_df(10)
    report = run_drift_analysis(
        df,
        df,
        current_metadata=_meta(),
        reference_metadata=_meta(),
        settings=_settings(tmp_path, min_sample_size=30),
        write_reports=False,
    )
    by_source = {r.source: r.status for r in report.results}
    assert by_source["bienici"] == "insufficient_history"
    assert by_source["pap"] == "skipped_frozen"


def test_drift_identical_distributions_and_writes_reports(tmp_path: Path) -> None:
    df = _make_df(60)
    cfg = _settings(tmp_path)
    report = run_drift_analysis(
        df,
        df,
        current_metadata=_meta(),
        reference_metadata=_meta(),
        settings=cfg,
        write_reports=True,
    )

    assert report.status == "ok"
    assert report.warning_count == 0
    assert Path(cfg.html_report_path).exists()
    assert Path(cfg.json_report_path).exists()
    payload = json.loads(Path(cfg.json_report_path).read_text(encoding="utf-8"))
    assert payload["blocking"] is False
    assert payload["method"] == "wasserstein"


def test_drift_shifted_distribution_warns_non_blocking(tmp_path: Path) -> None:
    ref = _make_df(80, rent_shift=0.0, seed=1)
    cur = _make_df(80, rent_shift=400.0, seed=2)
    report = run_drift_analysis(
        cur,
        ref,
        current_metadata=_meta(),
        reference_metadata=_meta(),
        settings=_settings(tmp_path),
        write_reports=False,
    )

    assert report.status == "warning"
    assert report.to_dict()["blocking"] is False
    rent_check = next(
        r
        for r in report.results
        if r.source == "bienici" and r.column == "price_total_eur"
    )
    assert rent_check.drift_detected is True
    assert rent_check.status == "warning"
    assert (rent_check.drift_score or 0.0) > 0.1


def test_scheduled_drift_compares_only_common_portals(tmp_path):
    reference = _make_df(60)
    current = reference[reference.source_site != "pap"]
    metadata = {
        "mode": "scheduled",
        "excluded_sources": ["pap"],
        "sources": {"bienici": {"mode": "live"}},
    }
    report = run_drift_analysis(
        current,
        reference,
        current_metadata=metadata,
        reference_metadata=_meta(),
        settings=_settings(tmp_path),
        write_reports=False,
    )
    assert report.status == "ok"
    assert {r.source for r in report.results} == {"bienici"}
    assert all(
        r.reference_size == r.current_size == 60 and r.drift_score == 0
        for r in report.results
    )
    only_pap = reference[reference.source_site == "pap"]
    report = run_drift_analysis(
        current,
        only_pap,
        current_metadata=metadata,
        reference_metadata=_meta(),
        settings=_settings(tmp_path),
        write_reports=False,
    )
    assert report.status == "insufficient_history"
    assert all(r.drift_score is None and r.reference_size == 0 for r in report.results)
