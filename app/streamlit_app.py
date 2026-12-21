"""Read-only Streamlit foundation for the Marseille Rental Market Observatory."""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from rentalmarketmarseille.kpis import (
    compute_dpe_fg_share,
    compute_headline_kpis,
    summarize_by_portal,
    summarize_by_zone,
    summarize_dpe_by_furnishing,
    summarize_zone_by_property_type,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.toml"
CACHE_TTL_SECONDS = 3600


def _load_project_config() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        return {}
    with CONFIG_PATH.open("rb") as fh:
        return tomllib.load(fh)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_publication_paths() -> tuple[Path, Path, str]:
    """Resolve active Parquet and metadata paths via config.toml / project root.

    Prefers ``<data_dir>/published/`` when present; otherwise follows
    ``<data_dir>/<processed_subdir>/current.json``.
    """
    cfg = _load_project_config()
    paths_cfg = cfg.get("paths", {})
    pipeline_cfg = cfg.get("pipeline", {})

    data_dir = Path(os.environ.get("DATA_DIR", paths_cfg.get("data_dir", "data")))
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    processed_subdir = paths_cfg.get("processed_subdir", "processed")
    parquet_name = pipeline_cfg.get(
        "output_filename", "marseille_analysis_ready.parquet"
    )
    meta_name = pipeline_cfg.get("metadata_filename", "metadata.json")

    published_dir = data_dir / "published"
    published_parquet = published_dir / parquet_name
    published_meta = published_dir / meta_name
    if published_parquet.is_file() and published_meta.is_file():
        return published_parquet, published_meta, "published"

    processed_dir = data_dir / processed_subdir
    pointer_path = processed_dir / "current.json"
    if not pointer_path.is_file():
        raise FileNotFoundError(
            f"No publication found at {published_dir} and no pointer file at {pointer_path}."
        )

    with pointer_path.open("r", encoding="utf-8") as fh:
        pointer = json.load(fh)

    dataset_rel = pointer.get("dataset_path")
    metadata_rel = pointer.get("metadata_path")
    if not dataset_rel or not metadata_rel:
        raise ValueError(
            f"Invalid pointer contract in {pointer_path}: missing dataset_path or metadata_path."
        )

    return processed_dir / dataset_rel, processed_dir / metadata_rel, "processed"


def _read_metadata(metadata_path: Path) -> dict[str, Any]:
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner="Loading published dataset...")
def load_published_dataset(
    dataset_path_str: str,
    expected_fingerprint: str | None,
    cache_key: str,
) -> pd.DataFrame:
    """Load the Parquet dataset and verify its SHA-256 fingerprint."""
    del cache_key  # Included so Streamlit invalidates cache when publication changes.
    dataset_path = Path(dataset_path_str)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    actual_fingerprint = _sha256_file(dataset_path)
    if expected_fingerprint and actual_fingerprint != expected_fingerprint:
        raise ValueError(
            "Dataset fingerprint mismatch between Parquet file and metadata.json "
            f"(expected {expected_fingerprint[:12]}..., got {actual_fingerprint[:12]}...)."
        )

    return pd.read_parquet(dataset_path)


def _render_sidebar_metadata(
    metadata: dict[str, Any],
    source_layer: str,
    dataset_path: Path,
) -> None:
    st.sidebar.header("Publication Info")
    st.sidebar.caption(
        "Counts represent observed **advertisements** (listings), "
        "not unique physical dwellings."
    )
    st.sidebar.markdown(
        f"**Layer:** `{source_layer}`  \n"
        f"**Run ID:** `{str(metadata.get('run_id', 'unknown'))[:12]}`  \n"
        f"**Mode:** `{metadata.get('mode', 'unknown')}`  \n"
        f"**Published at:** `{metadata.get('published_at') or metadata.get('finished_at') or 'n/a'}`  \n"
        f"**File:** `{dataset_path.name}`"
    )

    fingerprint = metadata.get("dataset_fingerprint")
    if fingerprint:
        st.sidebar.markdown(f"**Fingerprint:** `{str(fingerprint)[:12]}...`")

    st.sidebar.subheader("Source Acquisition")
    sources = metadata.get("sources", {})
    if sources:
        for name, info in sources.items():
            mode = info.get("mode", "unknown")
            acquired = info.get("acquired_on") or "not recorded (frozen)"
            rows = info.get("row_count", "n/a")
            st.sidebar.markdown(
                f"- **{name.capitalize()}**: `{mode}` | {rows} rows | `{acquired}`"
            )
    else:
        st.sidebar.info("No per-source acquisition metadata available.")


def main() -> None:
    st.set_page_config(
        page_title="Marseille Rental Market",
        page_icon="ðŸ ",
        layout="wide",
    )
    st.title("Marseille Rental Market Observatory")
    st.caption(
        "Read-only dashboard powered by validated pipeline snapshots and "
        "reusable KPI functions. Counts reflect **advertisements**, not unique dwellings."
    )

    try:
        dataset_path, metadata_path, source_layer = resolve_publication_paths()
        metadata = _read_metadata(metadata_path)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        st.error(f"Could not locate a valid published dataset: {exc}")
        st.stop()

    expected_fingerprint = metadata.get("dataset_fingerprint")
    cache_key = (
        f"{metadata.get('run_id', '')}:{metadata.get('published_at', '')}:"
        f"{expected_fingerprint or dataset_path.stat().st_mtime_ns}"
    )

    try:
        df = load_published_dataset(
            str(dataset_path),
            expected_fingerprint,
            cache_key,
        )
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Dataset validation failed: {exc}")
        st.stop()

    _render_sidebar_metadata(metadata, source_layer, dataset_path)

    budget_eur = st.sidebar.number_input(
        "Student budget threshold (EUR/month)",
        min_value=300.0,
        max_value=2500.0,
        value=800.0,
        step=50.0,
    )

    headline = compute_headline_kpis(df, budget_eur=budget_eur)
    dpe_fg = compute_dpe_fg_share(df)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Advertisements", f"{headline.listing_count:,}")
    col2.metric("Median rent", f"{headline.median_rent_eur:.0f} EUR")
    col3.metric("Median price / m²", f"{headline.median_price_per_m2:.2f} EUR")
    col4.metric(f"<= {budget_eur:.0f} EUR", f"{headline.affordability_pct:.1f}%")
    fg_val = dpe_fg["fg_share_of_known_pct"]
    col5.metric(
        "DPE F/G (known)",
        "n/a" if pd.isna(fg_val) else f"{fg_val:.1f}%",
        help=(
            f"Missing DPE grades: {dpe_fg['missing_dpe_count']} "
            f"({dpe_fg['missing_dpe_share_pct']:.1f}% of valid listings)."
        ),
    )

    st.divider()

    tab_portal, tab_zone, tab_cross = st.tabs(
        ["By Portal", "By Urban Zone", "Cross-Group Summaries"]
    )
    with tab_portal:
        st.subheader("Advertisements by Portal")
        st.dataframe(
            summarize_by_portal(
                df, budget_eur=budget_eur, portals=("bienici", "pap", "paruvendu")
            ),
            use_container_width=True,
            hide_index=True,
        )

    with tab_zone:
        st.subheader("Summary by Urban Zone")
        st.dataframe(
            summarize_by_zone(df, budget_eur=budget_eur),
            use_container_width=True,
            hide_index=True,
        )

    with tab_cross:
        st.subheader("Urban Zone Ã— Property Type")
        st.dataframe(
            summarize_zone_by_property_type(df),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("DPE Grade Ã— Furnishing Status")
        dpe_furn_df, excluded_count = summarize_dpe_by_furnishing(df)
        st.caption(
            f"Excluded listings with missing DPE grade or unknown furnishing: {excluded_count}"
        )
        st.dataframe(dpe_furn_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
