"""Load and validate settings for the ParuVendu HTML collector."""

import math
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from . import shared
from .utils import _read_fields


@dataclass(frozen=True)
class ParuvenduSettings:
    """Geography, URL patterns, pagination, and request timings for ParuVendu."""

    base_url: str
    search_url_template: str
    allowed_hosts: tuple[str, ...]
    listing_path_prefixes: tuple[str, ...]
    pages_per_arrondissement: int
    max_ads: int | None
    request_timeout: float
    search_delay: float
    detail_delay: float
    max_consecutive_failures: int
    raw_text_max_chars: int
    user_agent: str
    accept_language: str
    city: str
    postal_code_prefix: str
    valid_arrondissements: tuple[int, ...]

    def __post_init__(self) -> None:
        parts = urlsplit(self.base_url) if isinstance(self.base_url, str) else None
        if not parts or parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("base_url must be an absolute HTTP(S) URL")
        if (
            not isinstance(self.search_url_template, str)
            or "{postcode}" not in self.search_url_template
            or "{page}" not in self.search_url_template
        ):
            raise ValueError(
                "search_url_template must contain '{postcode}' and '{page}' placeholders"
            )
        if not isinstance(self.allowed_hosts, tuple) or not self.allowed_hosts:
            raise ValueError("allowed_hosts must be a non-empty tuple")
        if (
            not isinstance(self.listing_path_prefixes, tuple)
            or not self.listing_path_prefixes
        ):
            raise ValueError("listing_path_prefixes must be a non-empty tuple")
        if (
            type(self.pages_per_arrondissement) is not int
            or self.pages_per_arrondissement <= 0
        ):
            raise ValueError("pages_per_arrondissement must be a positive integer")
        if self.max_ads is not None and (
            type(self.max_ads) is not int or self.max_ads <= 0
        ):
            raise ValueError("max_ads must be None or a positive integer")
        if (
            type(self.max_consecutive_failures) is not int
            or self.max_consecutive_failures <= 0
        ):
            raise ValueError("max_consecutive_failures must be a positive integer")
        if type(self.raw_text_max_chars) is not int or self.raw_text_max_chars <= 0:
            raise ValueError("raw_text_max_chars must be a positive integer")
        for name in ("request_timeout", "search_delay", "detail_delay"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number of seconds")
            if name == "request_timeout" and value <= 0:
                raise ValueError("request_timeout must be positive")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        for name in ("user_agent", "accept_language", "city"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.postal_code_prefix, str) or not (
            len(self.postal_code_prefix) == 3
            and self.postal_code_prefix.isascii()
            and self.postal_code_prefix.isdecimal()
        ):
            raise ValueError("postal_code_prefix must be a string of 3 digits")
        if (
            not isinstance(self.valid_arrondissements, tuple)
            or not self.valid_arrondissements
        ):
            raise ValueError("valid_arrondissements must be a non-empty tuple")
        if any(
            type(n) is not int or not 1 <= n <= 99 for n in self.valid_arrondissements
        ):
            raise ValueError("valid_arrondissements must contain integers from 1 to 99")

    @property
    def arrondissement_postcodes(self) -> tuple[str, ...]:
        """Return the configured postcodes in arrondissement order."""
        return tuple(
            f"{self.postal_code_prefix}{n:02d}" for n in self.valid_arrondissements
        )


def load_paruvendu_config(
    shared_path: Path | None = None, *, source_path: Path | None = None
) -> ParuvenduSettings:
    """Resolve shared settings from config.toml and source settings from paruvendu.toml."""
    shared_path = (
        shared.PROJECT_ROOT / shared_path if shared_path else shared.DEFAULT_CONFIG_PATH
    )
    source_path = shared_path.parent / (
        source_path or Path("config/sources/paruvendu.toml")
    )
    values = _read_fields(
        shared_path,
        {
            "geography": ("city", "postal_code_prefix"),
            "bounds": ("valid_arrondissements",),
        },
    )
    values.update(
        _read_fields(
            source_path,
            {
                "api": (
                    "base_url",
                    "search_url_template",
                    "allowed_hosts",
                    "listing_path_prefixes",
                ),
                "pagination": ("pages_per_arrondissement", "max_ads"),
                "requests": (
                    "request_timeout",
                    "search_delay",
                    "detail_delay",
                    "max_consecutive_failures",
                    "raw_text_max_chars",
                    "user_agent",
                    "accept_language",
                ),
            },
        )
    )
    for key in ("valid_arrondissements", "allowed_hosts", "listing_path_prefixes"):
        if not isinstance(values[key], list):
            raise TypeError(f"{key} must be a TOML array")
        values[key] = tuple(values[key])
    if values["max_ads"] == 0:
        values["max_ads"] = None
    return ParuvenduSettings(**values)
