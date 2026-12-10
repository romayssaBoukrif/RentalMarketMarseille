"""Load and validate settings for missing-charge imputation and feature enrichment."""

import math
from dataclasses import dataclass
from pathlib import Path

from . import shared
from .utils import _read_fields


@dataclass(frozen=True)
class EnrichmentSettings:
    """Configuration for charge imputation and row-level feature engineering."""

    postal_code_prefix: str
    valid_arrondissements: tuple[int, ...]
    reference_name: str
    reference_latitude: float
    reference_longitude: float
    earth_radius_km: float
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    zone_by_arrondissement: dict[int, str]
    default_method: str
    random_seed: int
    cv_splits: int
    min_train_rows: int
    min_zipcode_samples: int
    rf_n_estimators: int
    rf_min_samples_leaf: int
    max_charges_eur: float
    max_charges_share: float
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    room_bins: tuple[float, ...]
    room_labels: tuple[str, ...]
    dpe_grades: tuple[str, ...]
    untrusted_text_sources: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.postal_code_prefix, str)
            or len(self.postal_code_prefix) != 3
            or not self.postal_code_prefix.isdecimal()
        ):
            raise ValueError("postal_code_prefix must be a 3-digit string")
        if (
            not isinstance(self.valid_arrondissements, tuple)
            or not self.valid_arrondissements
        ):
            raise ValueError("valid_arrondissements must be a non-empty tuple")
        if not isinstance(self.reference_name, str) or not self.reference_name.strip():
            raise ValueError("reference_name must be a non-empty string")
        for name in (
            "reference_latitude",
            "reference_longitude",
            "earth_radius_km",
            "lat_min",
            "lat_max",
            "lon_min",
            "lon_max",
            "max_charges_eur",
            "max_charges_share",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.earth_radius_km <= 0:
            raise ValueError("earth_radius_km must be positive")
        if not (self.lat_min < self.lat_max and self.lon_min < self.lon_max):
            raise ValueError("geography bounds must satisfy min < max")
        if not (
            self.lat_min <= self.reference_latitude <= self.lat_max
            and self.lon_min <= self.reference_longitude <= self.lon_max
        ):
            raise ValueError("reference coordinates must lie inside geography bounds")
        missing_arr = set(self.valid_arrondissements) - set(
            self.zone_by_arrondissement.keys()
        )
        if missing_arr:
            raise ValueError(
                f"geography.zones missing arrondissements: {sorted(missing_arr)}"
            )
        if self.default_method not in ("random_forest", "median"):
            raise ValueError("default_method must be 'random_forest' or 'median'")
        for name in (
            "random_seed",
            "cv_splits",
            "min_train_rows",
            "min_zipcode_samples",
            "rf_n_estimators",
            "rf_min_samples_leaf",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.cv_splits < 2:
            raise ValueError("cv_splits must be at least 2")
        if self.min_train_rows < self.cv_splits:
            raise ValueError("min_train_rows must be at least cv_splits")
        if self.rf_n_estimators < 1 or self.rf_min_samples_leaf < 1:
            raise ValueError("rf_n_estimators and rf_min_samples_leaf must be >= 1")
        if self.max_charges_eur <= 0 or not (0 < self.max_charges_share <= 1):
            raise ValueError("invalid charge upper bounds")
        if len(self.room_labels) != len(self.room_bins):
            raise ValueError("room_labels must have the same length as room_bins")
        if not self.dpe_grades:
            raise ValueError("dpe_grades must be non-empty")


def load_enrichment_config(path: Path | None = None) -> EnrichmentSettings:
    """Load and validate enrichment and imputation parameters from config.toml."""
    config_path = path or shared.DEFAULT_CONFIG_PATH
    if not config_path.is_absolute():
        config_path = shared.PROJECT_ROOT / config_path

    import tomllib

    values = _read_fields(
        config_path,
        {
            "geography": ("postal_code_prefix",),
            "bounds": ("valid_arrondissements",),
            "imputation": (
                "default_method",
                "random_seed",
                "cv_splits",
                "min_train_rows",
                "min_zipcode_samples",
                "rf_n_estimators",
                "rf_min_samples_leaf",
                "max_charges_eur",
                "max_charges_share",
                "numeric_features",
                "categorical_features",
            ),
            "features": (
                "room_bins",
                "room_labels",
                "dpe_grades",
                "untrusted_text_sources",
            ),
        },
    )

    with config_path.open("rb") as file:
        raw = tomllib.load(file)

    geo = raw.get("geography", {})
    ref = geo.get("reference")
    if not isinstance(ref, dict):
        raise TypeError(f"{config_path}: expected [geography.reference] table")
    for key in ("name", "latitude", "longitude", "earth_radius_km"):
        if key not in ref:
            raise ValueError(f"{config_path}: missing geography.reference.{key}")
        values[key] = ref[key]

    gbounds = geo.get("bounds")
    if not isinstance(gbounds, dict):
        raise TypeError(f"{config_path}: expected [geography.bounds] table")
    for key in ("lat_min", "lat_max", "lon_min", "lon_max"):
        if key not in gbounds:
            raise ValueError(f"{config_path}: missing geography.bounds.{key}")
        values[key] = gbounds[key]
    zones_table = raw.get("geography", {}).get("zones")
    if not isinstance(zones_table, dict):
        raise TypeError(f"{config_path}: expected [geography.zones] table")
    if not zones_table:
        raise ValueError(f"{config_path}: empty [geography.zones] table")

    zone_by_arr: dict[int, str] = {}
    for zone_label, arr_list in zones_table.items():
        if not isinstance(arr_list, list):
            raise TypeError(f"geography.zones.{zone_label} must be a list")
        for arr in arr_list:
            arr_int = int(arr)
            if arr_int in zone_by_arr:
                raise ValueError(
                    f"Duplicate arrondissement {arr_int} in geography.zones"
                )
            zone_by_arr[arr_int] = str(zone_label)

    return EnrichmentSettings(
        postal_code_prefix=str(values["postal_code_prefix"]),
        valid_arrondissements=tuple(int(a) for a in values["valid_arrondissements"]),
        reference_name=str(values["name"]),
        reference_latitude=float(values["latitude"]),
        reference_longitude=float(values["longitude"]),
        earth_radius_km=float(values["earth_radius_km"]),
        lat_min=float(values["lat_min"]),
        lat_max=float(values["lat_max"]),
        lon_min=float(values["lon_min"]),
        lon_max=float(values["lon_max"]),
        zone_by_arrondissement=zone_by_arr,
        default_method=str(values["default_method"]),
        random_seed=int(values["random_seed"]),
        cv_splits=int(values["cv_splits"]),
        min_train_rows=int(values["min_train_rows"]),
        min_zipcode_samples=int(values["min_zipcode_samples"]),
        rf_n_estimators=int(values["rf_n_estimators"]),
        rf_min_samples_leaf=int(values["rf_min_samples_leaf"]),
        max_charges_eur=float(values["max_charges_eur"]),
        max_charges_share=float(values["max_charges_share"]),
        numeric_features=tuple(str(c) for c in values["numeric_features"]),
        categorical_features=tuple(str(c) for c in values["categorical_features"]),
        room_bins=tuple(float(b) for b in values["room_bins"]),
        room_labels=tuple(str(lbl) for lbl in values["room_labels"]),
        dpe_grades=tuple(str(g) for g in values["dpe_grades"]),
        untrusted_text_sources=tuple(str(s) for s in values["untrusted_text_sources"]),
    )
