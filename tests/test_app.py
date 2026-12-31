"""Smoke and state tests for the Streamlit application using AppTest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from rentalmarketmarseille.kpis import DPE_ORDER, PROPERTY_TYPE_ORDER, ZONE_ORDER

APP_PATH = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sample_frame() -> pd.DataFrame:
    sources = ["bienici", "pap", "paruvendu"]
    zones = list(ZONE_ORDER)
    prop_types = list(PROPERTY_TYPE_ORDER)
    dpes = list(DPE_ORDER)
    rows = []
    for i in range(12):
        surface = 25.0 + i * 5
        price = 550.0 + i * 65
        rows.append(
            {
                "listing_id": f"id-{i}",
                "source_site": sources[i % len(sources)],
                "urban_zone": zones[i % len(zones)],
                "arrondissement": 1 + (i % 16),
                "property_type_label": prop_types[i % len(prop_types)],
                "surface_m2": surface,
                "price_total_eur": price,
                "upfront_move_in_cost_eur": price * 2.5,
                "price_per_m2": round(price / surface, 2),
                "dpe_class": dpes[i % len(dpes)],
                "rooms": 1 + (i % 4),
                "is_furnished_binary": i % 2,
                "charges_imputed": i % 3 == 0,
                "duplicate_candidate": False,
            }
        )
    return pd.DataFrame(rows)


def _write_publication(
    data_dir: Path,
    frame: pd.DataFrame,
    *,
    mode: str = "frozen",
    published_at: str = "2026-12-30T10:00:00Z",
    fingerprint_override: str | None = None,
) -> Path:
    pub_dir = data_dir / "published"
    pub_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = pub_dir / "marseille_analysis_ready.parquet"
    meta_path = pub_dir / "metadata.json"

    frame.to_parquet(parquet_path, index=False)
    metadata = {
        "version": 1,
        "status": "success",
        "run_id": "test-run-001",
        "mode": mode,
        "published_at": published_at,
        "dataset_fingerprint": fingerprint_override or _sha256(parquet_path),
        "row_counts": {"final": len(frame)},
        "sources": {
            "bienici": {
                "mode": mode,
                "acquired_on": "2026-12-30",
                "row_count": len(frame),
            },
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return pub_dir


def test_app_starts_and_renders_navigation_tabs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_publication(tmp_path, _sample_frame())
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    titles = [t.value for t in at.title]
    assert "Market Overview" in titles

    button_keys = {b.key for b in at.sidebar.button}
    assert {
        "nav_Market Overview",
        "nav_Rental Affordability",
        "nav_Adjusted Rental Prices",
    }.issubset(button_keys)

    sidebar_md = " ".join(m.value for m in at.sidebar.markdown)
    assert "Data mode:" in sidebar_md
    assert "Frozen" in sidebar_md


def test_app_switches_pages_without_exceptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_publication(tmp_path, _sample_frame())
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    for nav_key, expected_title in (
        ("nav_Rental Affordability", "Rental Affordability"),
        ("nav_Adjusted Rental Prices", "Adjusted Rental Prices"),
        ("nav_Market Overview", "Market Overview"),
    ):
        btn = next(b for b in at.sidebar.button if b.key == nav_key)
        at = btn.click().run()
        assert not at.exception
        assert expected_title in [t.value for t in at.title]


def test_app_missing_dataset_shows_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "does_not_exist"))

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    assert any(
        "Could not locate a valid published dataset" in e.value for e in at.error
    )


def test_app_fingerprint_mismatch_shows_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_publication(
        tmp_path,
        _sample_frame(),
        fingerprint_override="0" * 64,
    )
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    assert any("Dataset validation failed" in e.value for e in at.error)


def test_app_empty_dataset_does_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_df = _sample_frame().iloc[0:0].copy()
    _write_publication(tmp_path, empty_df)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception


def test_app_stale_metadata_still_renders_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_publication(
        tmp_path,
        _sample_frame(),
        published_at="2025-01-15T08:00:00Z",
    )
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    sidebar_md = " ".join(m.value for m in at.sidebar.markdown)
    assert "15 Jan 2025" in sidebar_md
