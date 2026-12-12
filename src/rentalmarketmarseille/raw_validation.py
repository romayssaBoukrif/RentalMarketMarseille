"""Pandera schema validation for raw Bienici, PAP, and ParuVendu source batches."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import pandas as pd
import pandera.pandas as pa

from .snapshots import SourceMetadata
from .sources._pap_listing import PAP_COLUMNS
from .sources.paruvendu import PARUVENDU_COLUMNS

RawSourceName = Literal["bienici", "pap", "paruvendu"]

EXPECTED_SOURCE_SITE: dict[RawSourceName, str] = {
    "bienici": "Bienici",
    "pap": "PAP",
    "paruvendu": "ParuVendu",
}

BIENICI_REQUIRED_COLUMNS: tuple[str, ...] = (
    "source_site",
    "id",
    "url",
    "title",
    "property_type",
    "price_total_eur",
    "charges_eur",
    "depot_garantie_eur",
    "honoraires_eur",
    "surface_m2",
    "rooms",
    "bedrooms",
    "bathrooms",
    "floor",
    "city",
    "zipcode",
    "district",
    "latitude",
    "longitude",
    "dpe_class",
    "ges_class",
    "heating",
    "is_furnished",
    "has_elevator",
    "has_balcony_terrace",
    "has_cellar",
    "has_parking",
    "raw_text",
)

PAP_REQUIRED_COLUMNS: tuple[str, ...] = tuple(PAP_COLUMNS)
PARUVENDU_REQUIRED_COLUMNS: tuple[str, ...] = tuple(PARUVENDU_COLUMNS)


class RawValidationError(RuntimeError):
    """Raised when a raw source batch or its provenance fails schema validation."""

    def __init__(
        self,
        source: str,
        message: str,
        violations: list[dict[str, object]] | None = None,
    ) -> None:
        self.source = source
        self.violations = violations or []
        super().__init__(f"[{source}] {message}")


def _non_empty_text(series: pd.Series) -> pd.Series:
    return series.notna() & series.astype("string").str.strip().ne("")


def _positive_when_present(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.isna() | numeric.gt(0)


def _non_negative_when_present(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.isna() | numeric.ge(0)


def _valid_latitude_when_present(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.isna() | numeric.between(-90.0, 90.0)


def _valid_longitude_when_present(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.isna() | numeric.between(-180.0, 180.0)


def _source_site_column(expected_label: str) -> pa.Column:
    return pa.Column(
        None,
        nullable=False,
        checks=[
            pa.Check(
                lambda s: s.astype("string").str.strip().eq(expected_label),
                error=f"source_site must equal {expected_label!r}",
            )
        ],
    )


def _optional_text_column(*, allow_empty: bool = True) -> pa.Column:
    checks = []
    if not allow_empty:
        checks.append(
            pa.Check(
                _non_empty_text,
                error="required text field cannot be null or blank",
            )
        )
    return pa.Column(
        None,
        nullable=allow_empty,
        checks=checks,
    )


def _optional_positive_float() -> pa.Column:
    return pa.Column(
        float,
        coerce=True,
        nullable=True,
        checks=[
            pa.Check(
                _positive_when_present,
                error="numeric measurement must be strictly positive when present",
            )
        ],
    )


def _optional_non_negative_float() -> pa.Column:
    return pa.Column(
        float,
        coerce=True,
        nullable=True,
        checks=[
            pa.Check(
                _non_negative_when_present,
                error="numeric amount or count must be >= 0 when present",
            )
        ],
    )


def build_bienici_raw_schema() -> pa.DataFrameSchema:
    """Build the Pandera contract for raw Bienici collector output."""
    return pa.DataFrameSchema(
        columns={
            "source_site": _source_site_column("Bienici"),
            "id": _optional_text_column(allow_empty=True),
            "url": _optional_text_column(allow_empty=True),
            "title": _optional_text_column(allow_empty=True),
            "property_type": _optional_text_column(allow_empty=True),
            "price_total_eur": _optional_positive_float(),
            "charges_eur": _optional_non_negative_float(),
            "depot_garantie_eur": _optional_non_negative_float(),
            "honoraires_eur": _optional_non_negative_float(),
            "surface_m2": _optional_positive_float(),
            "rooms": _optional_non_negative_float(),
            "bedrooms": _optional_non_negative_float(),
            "bathrooms": _optional_non_negative_float(),
            "floor": pa.Column(float, coerce=True, nullable=True),
            "city": _optional_text_column(allow_empty=True),
            "zipcode": _optional_text_column(allow_empty=True),
            "district": _optional_text_column(allow_empty=True),
            "latitude": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[
                    pa.Check(
                        _valid_latitude_when_present,
                        error="latitude must lie within [-90, 90] when present",
                    )
                ],
            ),
            "longitude": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[
                    pa.Check(
                        _valid_longitude_when_present,
                        error="longitude must lie within [-180, 180] when present",
                    )
                ],
            ),
            "dpe_class": _optional_text_column(allow_empty=True),
            "ges_class": _optional_text_column(allow_empty=True),
            "heating": _optional_text_column(allow_empty=True),
            "is_furnished": _optional_text_column(allow_empty=True),
            "has_elevator": _optional_text_column(allow_empty=True),
            "has_balcony_terrace": _optional_text_column(allow_empty=True),
            "has_cellar": _optional_text_column(allow_empty=True),
            "has_parking": _optional_text_column(allow_empty=True),
            "raw_text": _optional_text_column(allow_empty=True),
        },
        strict=False,
        ordered=False,
    )


def build_pap_raw_schema() -> pa.DataFrameSchema:
    """Build the Pandera contract for raw PAP collector output and frozen PAP CSVs."""
    return pa.DataFrameSchema(
        columns={
            "source_site": _source_site_column("PAP"),
            "url": _optional_text_column(allow_empty=False),
            "title": _optional_text_column(allow_empty=False),
            "property_type": _optional_text_column(allow_empty=True),
            "price_total_eur": _optional_positive_float(),
            "surface_m2": _optional_positive_float(),
            "rooms": _optional_non_negative_float(),
            "bedrooms": _optional_non_negative_float(),
            "zipcode": _optional_text_column(allow_empty=True),
            "charges_eur": _optional_non_negative_float(),
            "depot_garantie_eur": _optional_non_negative_float(),
            "dpe_class": _optional_text_column(allow_empty=True),
            "ges_class": _optional_text_column(allow_empty=True),
            "is_furnished": _optional_text_column(allow_empty=True),
            "has_elevator": _optional_text_column(allow_empty=True),
            "has_balcony_terrace": _optional_text_column(allow_empty=True),
            "raw_text": _optional_text_column(allow_empty=True),
            "honoraires_eur": _optional_non_negative_float(),
        },
        strict=False,
        ordered=False,
    )


def build_paruvendu_raw_schema() -> pa.DataFrameSchema:
    """Build the Pandera contract for raw ParuVendu collector output."""
    return pa.DataFrameSchema(
        columns={
            "source_site": _source_site_column("ParuVendu"),
            "url": _optional_text_column(allow_empty=False),
            "property_type": _optional_text_column(allow_empty=True),
            "price_total_eur": _optional_positive_float(),
            "charges_eur": _optional_non_negative_float(),
            "depot_garantie_eur": _optional_non_negative_float(),
            "honoraires_eur": _optional_non_negative_float(),
            "surface_m2": _optional_positive_float(),
            "rooms": _optional_non_negative_float(),
            "bedrooms": _optional_non_negative_float(),
            "zipcode": _optional_text_column(allow_empty=True),
            "dpe_class": _optional_text_column(allow_empty=True),
            "ges_class": _optional_text_column(allow_empty=True),
            "dpe_consumption_kwh_m2_an": _optional_non_negative_float(),
            "ges_emissions_kg_co2_m2_an": _optional_non_negative_float(),
            "is_furnished": _optional_text_column(allow_empty=True),
            "has_elevator": _optional_text_column(allow_empty=True),
            "has_balcony_terrace": _optional_text_column(allow_empty=True),
            "heating": _optional_text_column(allow_empty=True),
            "floor": _optional_text_column(allow_empty=True),
            "exposure": _optional_text_column(allow_empty=True),
            "raw_text": _optional_text_column(allow_empty=True),
        },
        strict=False,
        ordered=False,
    )


RAW_SCHEMAS: dict[RawSourceName, pa.DataFrameSchema] = {
    "bienici": build_bienici_raw_schema(),
    "pap": build_pap_raw_schema(),
    "paruvendu": build_paruvendu_raw_schema(),
}

REQUIRED_COLUMNS_BY_SOURCE: dict[RawSourceName, tuple[str, ...]] = {
    "bienici": BIENICI_REQUIRED_COLUMNS,
    "pap": PAP_REQUIRED_COLUMNS,
    "paruvendu": PARUVENDU_REQUIRED_COLUMNS,
}


def _normalize_source_name(source: str) -> RawSourceName:
    normalized = source.strip().casefold()
    if normalized not in RAW_SCHEMAS:
        raise RawValidationError(
            source,
            f"Unknown source {source!r}; expected one of {tuple(RAW_SCHEMAS)}.",
        )
    return normalized  # type: ignore[return-value]


def _validate_provenance(
    source_key: RawSourceName,
    df: pd.DataFrame,
    metadata: SourceMetadata,
) -> None:
    if metadata.source != source_key:
        raise RawValidationError(
            source_key,
            f"Provenance source mismatch: expected {source_key!r}, got {metadata.source!r}.",
        )
    if metadata.status != "success":
        raise RawValidationError(
            source_key,
            f"Provenance status must be 'success', got {metadata.status!r}.",
        )
    if metadata.row_count != len(df):
        raise RawValidationError(
            source_key,
            f"Provenance row_count ({metadata.row_count}) does not match frame rows ({len(df)}).",
        )
    if not metadata.fingerprint.strip() or not metadata.snapshot_id.strip():
        raise RawValidationError(
            source_key,
            "Provenance metadata is missing a non-empty fingerprint or snapshot_id.",
        )


def validate_raw_source(
    source: str,
    df: pd.DataFrame,
    *,
    metadata: SourceMetadata | None = None,
) -> pd.DataFrame:
    """Validate a raw source DataFrame (and optional provenance) before transformation.

    Distinguishes invalid batch structure (missing columns, empty frames, wrong
    ``source_site``, unparseable numeric fields, negative prices/surfaces, or
    inconsistent provenance) from repairable dirty values handled downstream by
    integration and cleaning.
    """
    source_key = _normalize_source_name(source)

    if not isinstance(df, pd.DataFrame):
        raise RawValidationError(
            source_key,
            f"Expected a pandas DataFrame, got {type(df).__name__}.",
        )
    if df.empty:
        raise RawValidationError(
            source_key,
            "Raw batch is empty (0 rows); refusing to proceed with empty source.",
        )
    if df.columns.duplicated().any():
        dups = df.columns[df.columns.duplicated()].tolist()
        raise RawValidationError(
            source_key,
            f"Duplicate column names detected in raw batch: {dups}.",
        )

    required = REQUIRED_COLUMNS_BY_SOURCE[source_key]
    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        raise RawValidationError(
            source_key,
            f"Schema change detected — missing required columns: {missing_cols}.",
            violations=[{"check": "missing_columns", "columns": missing_cols}],
        )

    if metadata is not None:
        _validate_provenance(source_key, df, metadata)

    schema = RAW_SCHEMAS[source_key]
    try:
        validated = schema.validate(df.copy(), lazy=True)
    except pa.errors.SchemaErrors as exc:
        records = exc.failure_cases.to_dict(orient="records")
        summary = "; ".join(
            f"{row.get('column')}: {row.get('check')}" for row in records[:5]
        )
        raise RawValidationError(
            source_key,
            f"Raw schema validation failed ({len(records)} failure(s)): {summary}",
            violations=records,
        ) from exc

    return validated


def validate_raw_batch(
    frames: Mapping[str, pd.DataFrame],
    *,
    metadata: Mapping[str, SourceMetadata] | None = None,
    required_sources: tuple[RawSourceName, ...] = ("bienici", "pap", "paruvendu"),
) -> dict[RawSourceName, pd.DataFrame]:
    """Validate a complete multi-source ingestion batch before integration."""
    missing_sources = [src for src in required_sources if src not in frames]
    if missing_sources:
        raise RawValidationError(
            "batch",
            f"Incomplete raw batch — missing sources: {missing_sources}.",
            violations=[{"check": "missing_sources", "sources": missing_sources}],
        )

    validated_frames: dict[RawSourceName, pd.DataFrame] = {}
    for src in required_sources:
        src_meta = metadata.get(src) if metadata is not None else None
        validated_frames[src] = validate_raw_source(src, frames[src], metadata=src_meta)
    return validated_frames
