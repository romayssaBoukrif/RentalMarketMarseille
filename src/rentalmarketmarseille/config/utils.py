"""Helpers for reading project TOML files."""

import tomllib
from pathlib import Path
from typing import Any


def _read_fields(path: Path, sections: dict[str, tuple[str, ...]]) -> dict[str, Any]:
    """Read required fields, identifying the file and key if one is missing."""
    with path.open("rb") as file:
        raw = tomllib.load(file)
    values = {}
    for section, keys in sections.items():
        if section not in raw:
            raise ValueError(f"{path}: missing [{section}] table")
        table = raw[section]
        if not isinstance(table, dict):
            raise TypeError(f"{path}: expected a [{section}] table")
        for key in keys:
            if key not in table:
                raise ValueError(f"{path}: missing {section}.{key}")
            values[key] = table[key]
    return values
