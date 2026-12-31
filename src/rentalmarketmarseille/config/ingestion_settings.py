"""Load and validate ingestion policy and storage paths."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PureWindowsPath
from types import MappingProxyType
from typing import Literal

from . import shared
from .utils import _read_fields

Source = Literal["bienici", "pap", "paruvendu"]
SourceMode = Literal["frozen", "live"]
IngestionMode = Literal["frozen", "live", "scheduled"]
SOURCES: tuple[Source, ...] = ("bienici", "pap", "paruvendu")
SOURCE_MODES = ("frozen", "live")
INGESTION_MODES = (*SOURCE_MODES, "scheduled")


def _relative_path(value: str, key: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty relative path")
    parts = re.split(r"[/\\]", value)
    if any(
        not part
        or part in (".", "..")
        or part.endswith((".", " "))
        or PureWindowsPath(part).is_reserved()
        or re.search(r'[<>:"|?*\x00-\x1f]', part)
        for part in parts
    ):
        raise ValueError(f"{key} must be a safe relative path")
    return Path(*parts)


def _overlap(first: Path, second: Path) -> bool:
    return first.is_relative_to(second) or second.is_relative_to(first)


@dataclass(frozen=True)
class IngestionSettings:
    """Validated paths, acquisition modes and historical dates."""

    config_path: Path
    frozen_paths: Mapping[Source, Path]
    raw_dir: Path
    processed_dir: Path
    manifest_name: str
    default_mode: IngestionMode
    scheduled: Mapping[Source, Literal["live", "frozen", "excluded"]]
    live_allowed: Mapping[Source, bool]
    frozen_acquired_on: Mapping[Source, date]

    def __post_init__(self) -> None:
        if self.default_mode != "frozen":
            raise ValueError(
                "ingestion.default_mode must be frozen; other modes require an explicit call"
            )
        for name in ("frozen_paths", "scheduled", "live_allowed", "frozen_acquired_on"):
            mapping = getattr(self, name)
            if not isinstance(mapping, Mapping) or set(mapping) - set(SOURCES):
                raise ValueError(f"{name} must be a mapping with known source names")
            if name != "frozen_acquired_on" and set(mapping) != set(SOURCES):
                raise ValueError(f"{name} must specify all three sources")
            object.__setattr__(self, name, MappingProxyType(dict(mapping)))
        for source in SOURCES:
            if type(self.live_allowed[source]) is not bool:
                raise ValueError(f"live_allowed.{source} must be boolean")
            if self.scheduled[source] not in (*SOURCE_MODES, "excluded"):
                raise ValueError(f"Invalid scheduled mode for {source}")
            if self.scheduled[source] == "live" and not self.live_allowed[source]:
                raise ValueError(
                    f"Scheduled live acquisition for {source} is unauthorized"
                )
        if not self.active_sources("scheduled"):
            raise ValueError("Scheduled ingestion requires at least one active source")
        for source, acquired_on in self.frozen_acquired_on.items():
            if type(acquired_on) is not date:
                raise ValueError(
                    f"frozen_acquired_on.{source} must be an unquoted TOML date"
                )

        manifest = _relative_path(self.manifest_name, "manifest_name")
        if len(manifest.parts) != 1 or manifest.suffix.lower() != ".json":
            raise ValueError("manifest_name must be a JSON filename")
        frozen = {source: path.resolve() for source, path in self.frozen_paths.items()}
        if len(set(frozen.values())) != len(SOURCES):
            raise ValueError("Frozen sources must use distinct files")
        object.__setattr__(self, "frozen_paths", MappingProxyType(frozen))
        raw, processed = self.raw_dir.resolve(), self.processed_dir.resolve()
        object.__setattr__(self, "raw_dir", raw)
        object.__setattr__(self, "processed_dir", processed)
        if _overlap(raw, processed) or any(
            _overlap(output, path.parent)
            for output in (raw, processed)
            for path in frozen.values()
        ):
            raise ValueError("Raw, processed and frozen locations must be separate")

    def excluded_sources(self, mode: IngestionMode) -> tuple[Source, ...]:
        if mode != "scheduled":
            return ()
        return tuple(s for s in SOURCES if self.scheduled[s] == "excluded")

    def active_sources(self, mode: IngestionMode) -> tuple[Source, ...]:
        excluded = self.excluded_sources(mode)
        return tuple(s for s in SOURCES if s not in excluded)


def load_ingestion_config(path: Path | None = None) -> IngestionSettings:
    """Reuse the shared data paths and load ingestion-specific settings."""
    path = (
        (shared.PROJECT_ROOT / path).resolve()
        if path is not None
        else shared.DEFAULT_CONFIG_PATH
    )
    project = shared.load_config(path)
    values = _read_fields(
        path,
        {
            "paths": ("raw_subdir", "processed_subdir"),
            "ingestion": (
                "manifest_name",
                "default_mode",
                "scheduled",
                "live_allowed",
                "frozen_acquired_on",
            ),
        },
    )
    raw_dir = project.data_dir / _relative_path(values.pop("raw_subdir"), "raw_subdir")
    processed_dir = project.data_dir / _relative_path(
        values.pop("processed_subdir"), "processed_subdir"
    )
    for output in (raw_dir, processed_dir):
        if not output.resolve().is_relative_to(project.data_dir.resolve()):
            raise ValueError(
                "Generated directories must stay inside the data directory"
            )
        if _overlap(output.resolve(), project.cleaning_dir.resolve()):
            raise ValueError(
                "Generated directories must be separate from historical cleaned data"
            )
    return IngestionSettings(
        config_path=path,
        frozen_paths={source: getattr(project, f"{source}_path") for source in SOURCES},
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        **values,
    )
