"""Unit tests for freshness and completeness monitoring checks."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from rentalmarketmarseille.config import MonitoringSettings
from rentalmarketmarseille.monitoring import (
    check_completeness,
    check_freshness,
    run_monitoring_checks,
)


def _settings(**overrides: object) -> MonitoringSettings:
    defaults: dict[str, object] = {
        "required_sources": ("bienici", "pap", "paruvendu"),
        "authorized_frozen_sources": frozenset({"pap"}),
        "max_age_days": 7,
        "warn_age_days": 3,
        "min_final_rows": 500,
        "min_source_rows": {"bienici": 200, "pap": 20, "paruvendu": 100},
        "max_drop_rate": 0.25,
        "warn_drop_rate": 0.15,
        "max_duplicate_candidate_rate": 0.30,
        "max_estimated_charges_rate": 0.60,
        "max_missing_rate": 0.05,
        "key_columns": (
            "price_total_eur",
            "surface_m2",
            "price_per_m2",
            "arrondissement",
        ),
    }
    defaults.update(overrides)
    return MonitoringSettings(**defaults)  # type: ignore[arg-type]


def _base_metadata(**overrides: object) -> dict[str, object]:
    meta: dict[str, object] = {
        "run_id": "test-run-001",
        "sources": {
            "bienici": {"mode": "live", "row_count": 650, "acquired_on": "2026-12-25"},
            "pap": {"mode": "frozen", "row_count": 60, "acquired_on": None},
            "paruvendu": {
                "mode": "live",
                "row_count": 300,
                "acquired_on": "2026-12-24",
            },
        },
        "row_counts": {"raw": 1010, "final": 920},
        "cross_source_duplicate_candidates": 100,
        "estimated_charges": 250,
    }
    meta.update(overrides)
    return meta


def test_freshness_live_fresh_and_authorized_frozen() -> None:
    now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
    results = {
        c.source: c for c in check_freshness(_base_metadata(), _settings(), now=now)
    }

    assert results["bienici"].severity == "ok"
    assert results["bienici"].value == 1
    assert results["paruvendu"].severity == "ok"
    assert results["paruvendu"].value == 2
    assert results["pap"].severity == "warning"
    assert "not counted as fresh" in results["pap"].message


def test_freshness_stale_live_source_is_blocking() -> None:
    now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
    meta = _base_metadata()
    meta["sources"]["bienici"]["acquired_on"] = "2026-12-10"  # type: ignore[index]

    results = {c.source: c for c in check_freshness(meta, _settings(), now=now)}
    assert results["bienici"].severity == "blocking"
    assert results["bienici"].value == 16


def test_freshness_warn_age_live_source() -> None:
    now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
    meta = _base_metadata()
    meta["sources"]["paruvendu"]["acquired_on"] = "2026-12-21"  # type: ignore[index]

    results = {c.source: c for c in check_freshness(meta, _settings(), now=now)}
    assert results["paruvendu"].severity == "warning"
    assert results["paruvendu"].value == 5


def test_freshness_missing_live_acquired_on_is_blocking() -> None:
    now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
    meta = _base_metadata()
    meta["sources"]["bienici"]["acquired_on"] = None  # type: ignore[index]

    results = {c.source: c for c in check_freshness(meta, _settings(), now=now)}
    assert results["bienici"].severity == "blocking"


def test_freshness_future_date_is_blocking() -> None:
    now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
    meta = _base_metadata()
    meta["sources"]["bienici"]["acquired_on"] = "2026-12-29"  # type: ignore[index]

    results = {c.source: c for c in check_freshness(meta, _settings(), now=now)}
    assert results["bienici"].severity == "blocking"
    assert results["bienici"].value == -3


def test_freshness_missing_source_is_blocking() -> None:
    now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
    meta = _base_metadata()
    del meta["sources"]["paruvendu"]  # type: ignore[attr-defined]

    results = {c.source: c for c in check_freshness(meta, _settings(), now=now)}
    assert results["paruvendu"].severity == "blocking"


def test_completeness_thresholds_and_missingness() -> None:
    meta = _base_metadata(
        row_counts={"raw": 1000, "final": 450},
        cross_source_duplicate_candidates=400,
        estimated_charges=350,
    )
    meta["sources"]["bienici"]["row_count"] = 100  # type: ignore[index]
    df = pd.DataFrame(
        {
            "price_total_eur": [800.0, None, 900.0, 1000.0],
            "surface_m2": [40.0, 45.0, 50.0, 55.0],
            "price_per_m2": [20.0, 21.0, 18.0, 18.2],
        }
    )

    by_name = {c.name: c for c in check_completeness(meta, _settings(), frame=df)}
    assert by_name["completeness:source_rows:bienici"].severity == "blocking"
    assert by_name["completeness:final_rows"].severity == "blocking"
    assert by_name["completeness:drop_rate"].severity == "blocking"
    assert by_name["completeness:duplicate_candidates"].severity == "warning"
    assert by_name["completeness:estimated_charges"].severity == "warning"
    assert by_name["completeness:missingness:price_total_eur"].severity == "blocking"
    assert by_name["completeness:column:arrondissement"].severity == "blocking"


def test_run_monitoring_checks_overall_status() -> None:
    now = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
    report = run_monitoring_checks(_base_metadata(), settings=_settings(), now=now)

    assert report.run_id == "test-run-001"
    assert report.status == "warning"
    assert len(report.blocking_failures) == 0
    assert len(report.warnings) == 1
    assert report.to_dict()["warning_count"] == 1


def test_scheduled_exclusions_preserve_active_checks():
    metadata = _base_metadata(mode="scheduled", excluded_sources=["pap"])
    del metadata["sources"]["pap"]
    report = run_monitoring_checks(
        metadata, settings=_settings(), now=datetime(2026, 12, 26, tzinfo=UTC)
    )
    assert {c.source for c in report.checks if c.source} == {"bienici", "paruvendu"}
    assert report.status == "ok"
    del metadata["sources"]["bienici"]
    report = run_monitoring_checks(
        metadata, settings=_settings(), now=datetime(2026, 12, 26, tzinfo=UTC)
    )
    assert report.status == "failure"
    assert {c.source for c in report.blocking_failures} == {"bienici"}
    metadata["mode"] = "frozen"
    assert any(c.source == "pap" for c in check_completeness(metadata, _settings()))
