"""Read project settings from config.toml (and the DATA_DIR environment variable)."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.toml"


@dataclass(frozen=True)
class Config:
    # Existing paths & file locations (preserved interface)
    data_dir: Path
    scraping_dir: Path
    cleaning_dir: Path
    bienici_path: Path
    pap_path: Path
    paruvendu_path: Path
    merged_path: Path
    analysis_ready_path: Path

    # Existing bounds (preserved interface)
    min_surface_m2: float
    valid_arrondissements: tuple[int, ...]

    # Extended bounds & cleaning thresholds
    max_surface_m2: float = 350.0
    min_rent_eur: float = 250.0
    max_rent_eur: float = 8000.0
    min_price_per_m2: float = 5.0
    max_price_per_m2: float = 80.0

    # Source URLs & collection settings
    bienici_url: str = "https://www.bienici.com/recherche/location/marseille-13000"
    pap_url: str = "https://www.pap.fr/annonce/locations-marseille-13-g439"
    paruvendu_url: str = "https://www.paruvendu.fr/immobilier/location/marseille-13/"
    max_pages_per_source: int = 50
    max_listings_per_source: int = 1000
    request_delay_min_sec: float = 1.5
    request_delay_max_sec: float = 3.5
    request_timeout_sec: float = 20.0
    max_retries: int = 3

    # Deduplication & imputation settings
    dedup_subset: tuple[str, ...] = ("arrondissement", "surface_m2", "loyer_cc_eur", "pieces")
    source_priority: tuple[str, ...] = ("bienici", "pap", "paruvendu")
    drop_missing_target: bool = True
    numeric_imputation_strategy: str = "median"
    categorical_imputation_strategy: str = "most_frequent"
    impute_by_arrondissement: bool = True
    default_furnished: bool = False


def load_config(path: Path | None = None) -> Config:
    """Load settings from TOML. DATA_DIR, when set, overrides paths.data_dir."""
    path = path or DEFAULT_CONFIG_PATH
    with open(path, "rb") as file:
        raw = tomllib.load(file)

    data_dir = Path(os.environ.get("DATA_DIR") or raw["paths"]["data_dir"])
    if not data_dir.is_absolute():
        data_dir = path.parent / data_dir

    scraping_dir = data_dir / raw["paths"]["scraping_subdir"]
    cleaning_dir = data_dir / raw["paths"]["cleaning_subdir"]

    sources = raw.get("sources", {})
    collection = raw.get("collection", {})
    bounds = raw["bounds"]
    cleaning = raw.get("cleaning", {})
    imputation = raw.get("imputation", {})

    return Config(
        data_dir=data_dir,
        scraping_dir=scraping_dir,
        cleaning_dir=cleaning_dir,
        bienici_path=scraping_dir / raw["files"]["bienici"],
        pap_path=scraping_dir / raw["files"]["pap"],
        paruvendu_path=scraping_dir / raw["files"]["paruvendu"],
        merged_path=cleaning_dir / raw["files"]["merged"],
        analysis_ready_path=cleaning_dir / raw["files"]["analysis_ready"],
        min_surface_m2=float(bounds["min_surface_m2"]),
        valid_arrondissements=tuple(int(a) for a in bounds["valid_arrondissements"]),
        max_surface_m2=float(bounds.get("max_surface_m2", 350.0)),
        min_rent_eur=float(bounds.get("min_rent_eur", 250.0)),
        max_rent_eur=float(bounds.get("max_rent_eur", 8000.0)),
        min_price_per_m2=float(bounds.get("min_price_per_m2", 5.0)),
        max_price_per_m2=float(bounds.get("max_price_per_m2", 80.0)),
        bienici_url=str(
            sources.get("bienici_url", "https://www.bienici.com/recherche/location/marseille-13000")
        ),
        pap_url=str(
            sources.get("pap_url", "https://www.pap.fr/annonce/locations-marseille-13-g439")
        ),
        paruvendu_url=str(
            sources.get(
                "paruvendu_url", "https://www.paruvendu.fr/immobilier/location/marseille-13/"
            )
        ),
        max_pages_per_source=int(collection.get("max_pages_per_source", 50)),
        max_listings_per_source=int(collection.get("max_listings_per_source", 1000)),
        request_delay_min_sec=float(collection.get("request_delay_min_sec", 1.5)),
        request_delay_max_sec=float(collection.get("request_delay_max_sec", 3.5)),
        request_timeout_sec=float(collection.get("request_timeout_sec", 20.0)),
        max_retries=int(collection.get("max_retries", 3)),
        dedup_subset=tuple(
            cleaning.get("dedup_subset", ["arrondissement", "surface_m2", "loyer_cc_eur", "pieces"])
        ),
        source_priority=tuple(cleaning.get("source_priority", ["bienici", "pap", "paruvendu"])),
        drop_missing_target=bool(cleaning.get("drop_missing_target", True)),
        numeric_imputation_strategy=str(imputation.get("numeric_strategy", "median")),
        categorical_imputation_strategy=str(
            imputation.get("categorical_strategy", "most_frequent")
        ),
        impute_by_arrondissement=bool(imputation.get("group_by_arrondissement", True)),
        default_furnished=bool(imputation.get("default_furnished", False)),
    )
