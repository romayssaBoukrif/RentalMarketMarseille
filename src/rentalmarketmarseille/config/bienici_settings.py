"""Load and validate settings for the Bienici collector."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from . import shared
from .utils import _read_fields


@dataclass(frozen=True)
class BieniciSettings:
    """Geography, endpoints, pagination, request timings in seconds and API filters."""

    suggest_url: str
    ads_url: str
    max_results: int
    page_size: int
    suggest_timeout: float
    ads_timeout: float
    suggest_delay: float
    page_delay: float
    city: str
    postal_code_prefix: str
    city_postcode: str
    valid_arrondissements: tuple[int, ...]
    filter_type: str
    property_types: tuple[str, ...]
    on_the_market: bool
    city_wide_only: bool = False

    def __post_init__(self) -> None:
        if type(self.city_wide_only) is not bool:
            raise ValueError("bienici_city_wide_only must be boolean")
        for name in ("suggest_url", "ads_url"):
            url = getattr(self, name)
            parts = urlsplit(url) if isinstance(url, str) else None
            if not parts or parts.scheme not in ("http", "https") or not parts.hostname:
                raise ValueError(f"{name} must be an absolute HTTP(S) URL")
        for name in ("max_results", "page_size"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("suggest_timeout", "ads_timeout", "suggest_delay", "page_delay"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number of seconds")
            if name.endswith("_timeout") and value <= 0:
                raise ValueError(f"{name} must be positive")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        for name in ("city", "filter_type"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        for name, length in (("postal_code_prefix", 3), ("city_postcode", 5)):
            value = getattr(self, name)
            if not isinstance(value, str) or not (
                len(value) == length and value.isascii() and value.isdecimal()
            ):
                raise ValueError(f"{name} must be a string of {length} digits")
        if (
            not isinstance(self.valid_arrondissements, tuple)
            or not self.valid_arrondissements
        ):
            raise ValueError("valid_arrondissements must be a non-empty tuple")
        if any(
            type(n) is not int or not 1 <= n <= 99 for n in self.valid_arrondissements
        ):
            raise ValueError("valid_arrondissements must contain integers from 1 to 99")
        if len(set(self.valid_arrondissements)) != len(self.valid_arrondissements):
            raise ValueError("valid_arrondissements must contain distinct numbers")
        if (
            not isinstance(self.property_types, tuple)
            or not self.property_types
            or any(
                not isinstance(item, str) or not item.strip()
                for item in self.property_types
            )
        ):
            raise ValueError(
                "property_types must be a non-empty tuple of non-empty strings"
            )
        if type(self.on_the_market) is not bool:
            raise ValueError("on_the_market must be a boolean")

    @property
    def arrondissement_postcodes(self) -> tuple[str, ...]:
        """Return the configured postcodes in arrondissement order."""
        return tuple(
            f"{self.postal_code_prefix}{n:02d}" for n in self.valid_arrondissements
        )


def load_bienici_config(
    shared_path: Path | None = None, *, source_path: Path | None = None
) -> BieniciSettings:
    """Resolve the shared path from the project root and source path from its parent."""
    shared_path = (
        shared.PROJECT_ROOT / shared_path if shared_path else shared.DEFAULT_CONFIG_PATH
    )
    source_path = shared_path.parent / (
        source_path or Path("config/sources/bienici.toml")
    )
    values = _read_fields(
        shared_path,
        {
            "geography": ("city", "postal_code_prefix", "city_postcode"),
            "bounds": ("valid_arrondissements",),
        },
    )
    values.update(
        _read_fields(
            source_path,
            {
                "api": ("suggest_url", "ads_url"),
                "pagination": ("max_results", "page_size"),
                "requests": (
                    "suggest_timeout",
                    "ads_timeout",
                    "suggest_delay",
                    "page_delay",
                ),
                "filters": ("filter_type", "property_types", "on_the_market"),
            },
        )
    )
    with shared_path.open("rb") as file:
        values["city_wide_only"] = tomllib.load(file)["geography"].get(
            "bienici_city_wide_only", False
        )
    for key in ("valid_arrondissements", "property_types"):
        if not isinstance(values[key], list):
            raise TypeError(f"{key} must be a TOML array")
        values[key] = tuple(values[key])
    return BieniciSettings(**values)
