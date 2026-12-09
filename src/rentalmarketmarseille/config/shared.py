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
    max_surface_m2: float = 500.0
    min_rent_eur: float = 250.0
    max_rent_eur: float = 10000.0
    min_price_per_m2: float = 8.0
    max_price_per_m2: float = 45.0
    max_rooms: int = 20
    max_charges_eur: float = 400.0
    max_charges_rent_ratio: float = 0.45
    max_deposit_rent_ratio: float = 2.2
    max_fees_per_m2: float = 20.0
    postal_code_prefix: str = "130"
    cross_source_keys: tuple[str, ...] = (
        "zipcode",
        "price_total_eur",
        "surface_m2",
        "rooms",
    )
    text_trusted_sources: tuple[str, ...] = ("bienici", "pap")

    @property
    def valid_zipcodes(self) -> tuple[str, ...]:
        """Return the valid 5-digit postcodes for configured arrondissements."""
        return tuple(
            f"{self.postal_code_prefix}{a:02d}" for a in self.valid_arrondissements
        )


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
        max_surface_m2=float(bounds.get("max_surface_m2", 500.0)),
        min_rent_eur=float(bounds.get("min_rent_eur", 250.0)),
        max_rent_eur=float(bounds.get("max_rent_eur", 10000.0)),
        min_price_per_m2=float(bounds.get("min_price_per_m2", 8.0)),
        max_price_per_m2=float(bounds.get("max_price_per_m2", 45.0)),
        max_rooms=int(bounds.get("max_rooms", 20)),
        max_charges_eur=float(bounds.get("max_charges_eur", 400.0)),
        max_charges_rent_ratio=float(bounds.get("max_charges_rent_ratio", 0.45)),
        max_deposit_rent_ratio=float(bounds.get("max_deposit_rent_ratio", 2.2)),
        max_fees_per_m2=float(bounds.get("max_fees_per_m2", 20.0)),
        postal_code_prefix=str(geography.get("postal_code_prefix", "130")),
        cross_source_keys=tuple(
            cleaning.get(
                "cross_source_keys",
                ["zipcode", "price_total_eur", "surface_m2", "rooms"],
            )
        ),
        text_trusted_sources=tuple(
            cleaning.get("text_trusted_sources", ["bienici", "pap"])
        ),
    )
