# Schema Validation & Publication Gate (`#11` and `#12`)

## Raw Source Contracts (`rentalmarketmarseille.raw_validation`)

`validate_raw_source` and `validate_raw_batch` validate raw collector outputs (live or frozen) and optional `SourceMetadata` provenance before integration:

- **Bien'ici (`BIENICI_RAW_SCHEMA`)**: 28 expected collector columns (`source_site == "Bienici"`).
- **PAP (`PAP_RAW_SCHEMA`)**: 18 required `PAP_COLUMNS` (`source_site == "PAP"`, non-empty `url` and `title`, `strict=False` to accept frozen CSVs with `price_per_m2`).
- **ParuVendu (`PARUVENDU_RAW_SCHEMA`)**: 22 required `PARUVENDU_COLUMNS` (`source_site == "ParuVendu"`, non-empty `url`).

### Structural Errors vs. Repairable Dirty Values

- **Rejected immediately (`RawValidationError`)**: empty frames (`0` rows), missing required columns (upstream schema drift), duplicate column names, wrong `source_site`, non-numeric strings in numeric fields, `price_total_eur <= 0` or `surface_m2 <= 0`, or inconsistent `SourceMetadata` (`source`, `status != "success"`, or `row_count` mismatch).
- **Permitted for downstream cleaning**: missing optional fees/amenities/energy grades and repairable dirty values (such as city-level `"13000"` zipcodes, `charges_eur > 400`, or lowercase DPE grades) handled by `integration.py` and `cleaning.py`.

## Final Analysis-Ready Publication Gate (`rentalmarketmarseille.validation`)

`validate_analysis_ready` enforces the final dataset contract before publication (`#13` and `#20`), raising `DatasetValidationError` on any violation instead of silently dropping bad batches:

- **Mandatory keys & Marseille geography**: non-empty `source_site`, valid Marseille postal code (`13001`–`13016`) matching `arrondissement` (`1`–`16`) and `urban_zone`, and bounded `price_total_eur`, `surface_m2`, and `price_per_m2`.
- **Source-scoped identity & duplicate policy**: every row requires a non-empty `listing_id` or `url`, and `(source_site, listing_id)` and `(source_site, url)` must be unique within each portal. Cross-source candidate duplicates (the same apartment advertised on two portals) are intentionally retained in the final table and exported separately by `deduplicate_listings`.
- **Cross-field consistency**:
  - `price_per_m2` matches `round(price_total_eur / surface_m2, 2)` within `0.05` EUR/m².
  - `charges_eur` respects configured upper bounds (`max_charges_eur` and `max_charges_rent_ratio`) and `net_rent_eur == round(price_total_eur - charges_eur, 2)`.
  - `charges_eur_estimated` and `charges_eur_source` (`observed`, `imputed_random_forest`, `imputed_median`, `missing`) match `charges_eur` presence.
  - `amenity_score` is `NaN` when `amenities_known_count == 0` and satisfies `0 <= amenity_score <= amenities_known_count <= 5` otherwise.
  - `gps_was_missing`, `has_exact_gps`, `has_valid_gps`, and `dist_vieux_port_km` are mutually consistent.
