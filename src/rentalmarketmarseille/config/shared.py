"""Shared project paths and settings."""

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.toml"


@dataclass(frozen=True)
class Config:
    data_dir: Path
    scraping_dir: Path
    cleaning_dir: Path
    bienici_path: Path
    pap_path: Path
    paruvendu_path: Path
    merged_path: Path
    analysis_ready_path: Path
    min_surface_m2: float
    valid_arrondissements: tuple[int, ...]
    max_surface_m2: float = 350.0
    min_rent_eur: float = 250.0
    max_rent_eur: float = 8000.0
    min_price_per_m2: float = 5.0
    max_price_per_m2: float = 80.0
    city: str = "Marseille"
    postal_code_prefix: str = "130"
    city_postcode: str = "13000"
    dedup_subset: tuple[str, ...] = ("arrondissement", "surface_m2", "loyer_cc_eur", "pieces")
    source_priority: tuple[str, ...] = ("bienici", "pap", "paruvendu")
    drop_missing_target: bool = True
    numeric_imputation_strategy: str = "median"
    categorical_imputation_strategy: str = "most_frequent"
    impute_by_arrondissement: bool = True
    default_furnished: bool = False


def load_config(path: Path | None = None) -> Config:
    """Load the settings. DATA_DIR, when set, wins over paths.data_dir in config.toml."""
    path = path or DEFAULT_CONFIG_PATH
    with open(path, "rb") as file:
        raw = tomllib.load(file)

    data_dir = Path(os.environ.get("DATA_DIR") or raw["paths"]["data_dir"])
    if not data_dir.is_absolute():
        data_dir = path.parent / data_dir

    scraping_dir = data_dir / raw["paths"]["scraping_subdir"]
    cleaning_dir = data_dir / raw["paths"]["cleaning_subdir"]

    bounds = raw["bounds"]
    geography = raw.get("geography", {})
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
        city=str(geography.get("city", "Marseille")),
        postal_code_prefix=str(geography.get("postal_code_prefix", "130")),
        city_postcode=str(geography.get("city_postcode", "13000")),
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
