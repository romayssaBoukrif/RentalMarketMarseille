"""Load shared integration rules from the project configuration."""

import math
import re
from dataclasses import dataclass
from pathlib import Path

from . import shared
from .utils import _read_fields


@dataclass(frozen=True)
class IntegrationSettings:
    commercial_types: tuple[str, ...]
    commercial_title_pattern: str
    max_charges_eur: float
    max_charges_rent_ratio: float

    def __post_init__(self) -> None:

        if (
            not isinstance(self.commercial_types, tuple)
            or not self.commercial_types
            or any(
                not isinstance(value, str) or not value.strip()
                for value in self.commercial_types
            )
        ):
            raise ValueError(
                "commercial_types must contain non-empty strings"
            )

        if (
            not isinstance(self.commercial_title_pattern, str)
            or not self.commercial_title_pattern.strip()
        ):
            raise ValueError(
                "commercial_title_pattern must be non-empty"
            )

        try:
            pattern = re.compile(
                self.commercial_title_pattern
            )
        except re.error as exc:
            raise ValueError(
                "Invalid commercial_title_pattern"
            ) from exc

        if pattern.groups:
            raise ValueError(
                "commercial_title_pattern must use noncapturing groups"
            )

        if (
            type(self.max_charges_eur) not in (int, float)
            or not math.isfinite(self.max_charges_eur)
            or self.max_charges_eur <= 0
        ):
            raise ValueError(
                "max_charges_eur must be positive and finite"
            )

        if (
            type(self.max_charges_rent_ratio) not in (int, float)
            or not math.isfinite(self.max_charges_rent_ratio)
            or not 0 < self.max_charges_rent_ratio <= 1
        ):
            raise ValueError(
                "max_charges_rent_ratio must be in (0, 1]"
            )


def load_integration_config(
    path: Path | None = None,
) -> IntegrationSettings:

    path = (
        shared.DEFAULT_CONFIG_PATH
        if path is None
        else shared.PROJECT_ROOT / path
    )

    values = _read_fields(
        path,
        {
            "integration": (
                "commercial_types",
                "commercial_title_pattern",
            ),
            "bounds": (
                "max_charges_eur",
                "max_charges_rent_ratio",
            ),
        },
    )

    if not isinstance(values["commercial_types"], list):
        raise TypeError(
            "commercial_types must be a TOML array"
        )

    values["commercial_types"] = tuple(
        values["commercial_types"]
    )

    return IntegrationSettings(**values)