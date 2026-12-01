"""Read project settings from config.toml (and the DATA_DIR environment variable)."""

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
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

    return Config(
        data_dir=data_dir,
        scraping_dir=scraping_dir,
        cleaning_dir=cleaning_dir,
        bienici_path=scraping_dir / raw["files"]["bienici"],
        pap_path=scraping_dir / raw["files"]["pap"],
        paruvendu_path=scraping_dir / raw["files"]["paruvendu"],
        merged_path=cleaning_dir / raw["files"]["merged"],
        analysis_ready_path=cleaning_dir / raw["files"]["analysis_ready"],
        min_surface_m2=float(raw["bounds"]["min_surface_m2"]),
        valid_arrondissements=tuple(int(a) for a in raw["bounds"]["valid_arrondissements"]),
    )