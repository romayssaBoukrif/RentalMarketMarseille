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
from market_overview import render_market_overview
from monitoring_view import render_monitoring
from rental_affordability import render_rental_affordability
from rental_comparisons import render_rental_comparisons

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

    dataset = processed_dir / dataset_rel
    metadata = processed_dir / metadata_rel
    if dataset.parent != metadata.parent or (
        pointer.get("run_id") and pointer["run_id"] != metadata.parent.name
    ):
        raise ValueError("Local files must belong to the same processed run.")
    return dataset, metadata, "processed"


def _read_metadata(metadata_path: Path) -> dict[str, Any]:
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner="Loading published dataset...")
def load_published_dataset(
    dataset_path_str: str,
    expected_fingerprint: str,
    cache_key: str,
) -> pd.DataFrame:
    """Load the Parquet dataset and verify its SHA-256 fingerprint."""
    del cache_key  # Included so Streamlit invalidates cache when publication changes.
    dataset_path = Path(dataset_path_str)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    actual_fingerprint = _sha256_file(dataset_path)
    if actual_fingerprint != expected_fingerprint:
        raise ValueError(
            "Dataset fingerprint mismatch between Parquet file and metadata.json "
            f"(expected {expected_fingerprint[:12]}..., got {actual_fingerprint[:12]}...)."
        )

    return pd.read_parquet(dataset_path)


def _render_sidebar_metadata(metadata: dict[str, Any], location: str) -> None:
    mode = metadata.get("mode")
    label = {"frozen": "Frozen", "live": "Live", "scheduled": "Scheduled"}.get(
        mode, "N/A"
    )
    origin = "Published" if location == "published" else "Local processed"
    event = (
        "Published"
        if location == "published" and metadata.get("published_at")
        else "Completed"
    )
    published = pd.to_datetime(
        metadata.get("published_at") or metadata.get("finished_at"), errors="coerce"
    )
    date = published.strftime("%d %b %Y") if pd.notna(published) else "N/A"
    st.sidebar.container(border=True).markdown(
        f"**Dataset:** {origin}  \n**Data mode:** {label}  \n**{event}:** {date}"
    )


def _navigation() -> str:
    pages = {
        "Market Overview": ":material/dashboard:",
        "Rental Affordability": ":material/account_balance_wallet:",
        "Adjusted Rental Prices": ":material/compare_arrows:",
        "Monitoring": ":material/monitor_heart:",
    }
    active = st.session_state.setdefault("market_section", "Market Overview")
    st.sidebar.subheader(":primary[:material/apartment:] Marseille Rental Market")
    with st.sidebar.container(gap="xsmall"):
        for title, icon in pages.items():
            st.button(
                title,
                key=f"nav_{title}",
                icon=icon,
                type="primary" if active == title else "tertiary",
                width="stretch",
                on_click=st.session_state.update,
                kwargs={"market_section": title},
            )
    return active


def main() -> None:
    st.set_page_config(
        page_title="Marseille Rental Market",
        page_icon=":material/apartment:",
        layout="wide",
    )

    try:
        dataset_path, metadata_path, location = resolve_publication_paths()
        metadata = _read_metadata(metadata_path)
        if not metadata.get("run_id") or not metadata.get("dataset_fingerprint"):
            raise ValueError("Missing dataset identity or fingerprint.")
        if metadata.get("status") != "success":
            raise ValueError("The pipeline did not validate this dataset.")
        if location == "processed" and metadata_path.parent.name != metadata["run_id"]:
            raise ValueError("Local metadata does not match the selected run.")
        if (
            location == "published"
            and metadata.get("dataset_path", dataset_path.name) != dataset_path.name
        ):
            raise ValueError("Published metadata identifies a different dataset.")
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        st.error(f"Could not locate a valid published dataset: {exc}")
        st.stop()

    expected_fingerprint = metadata.get("dataset_fingerprint")
    cache_key = (
        f"{metadata.get('run_id', '')}:{metadata.get('published_at', '')}:"
        f"{expected_fingerprint}:{dataset_path.stat().st_mtime_ns}"
    )

    try:
        df = load_published_dataset(
            str(dataset_path),
            expected_fingerprint,
            cache_key,
        )
        if len(df) != metadata.get("row_counts", {}).get("final", len(df)):
            raise ValueError("Dataset row count differs from metadata.")
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Dataset validation failed: {exc}")
        st.stop()

    section = _navigation()
    st.title(section)
    if section == "Rental Affordability":
        render_rental_affordability(df)
    elif section == "Adjusted Rental Prices":
        render_rental_comparisons(df, cache_key)
    elif section == "Monitoring":
        render_monitoring(metadata_path, metadata, published=location == "published")
    else:
        st.caption(
            "This snapshot covers part of Marseille’s rental market. Several advertisements "
            "may refer to the same dwelling."
        )
        render_market_overview(df)
    _render_sidebar_metadata(metadata, location)


if __name__ == "__main__":
    main()
