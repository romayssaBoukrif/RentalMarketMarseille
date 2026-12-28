# Reusable Rental-Market KPI Definitions (`#14`)

Implemented in `src/rentalmarketmarseille/kpis.py` and tested in `tests/test_kpis.py`.

## Scope & Unit Conventions

- **Unit of observation**: One validated source-scoped advertisement (`Bienici`, `PAP`, or `ParuVendu`) in the analysis-ready snapshot. Cross-portal deduplication is heuristic, so counts represent observed portal listings in the snapshot rather than unique physical dwellings or verified availability.
- **Temporal scope**: Snapshot acquisition dates recorded in the ingestion manifest (`metadata.json`), never lease-signing transaction dates.
- **Immutability & purity**: All functions accept a validated `pandas.DataFrame`, never mutate the input, and perform no network requests, disk writes, or UI state mutations.

## Core Indicators

| Indicator | Function | Unit | Formula & Exclusions |
| :--- | :--- | :--- | :--- |
| **Listing count** | `compute_headline_kpis` | listings | Count of validated rows with `price_total_eur > 0`, `surface_m2 > 0`, and `price_per_m2 > 0`. |
| **Median monthly rent** | `compute_headline_kpis` | EUR/month | Median of `price_total_eur` (rent including charges) across valid listings. |
| **Median price per m²** | `compute_headline_kpis` | EUR/m² | Median of per-listing `price_per_m2` (`features.py`), never `median(price) / median(surface)`. |
| **Rental affordability** | `compute_affordability`, `compute_budget_affordability_by_zone` | % of eligible listings | Share of eligible valid listings (after optional zone, type, and `furnished`/`unfurnished` filters) with `price_total_eur <= budget_eur` (default `800` EUR/month, inclusive). Empty groups return `NaN` (`undefined`), not `0.0%`. Zone stacked shares keep the full zone eligible count as denominator. |
| **Geographic / type / surface / DPE summaries** | `summarize_by_zone`, `summarize_by_arrondissement`, `summarize_by_property_type`, `summarize_by_surface_band`, `summarize_dpe_distribution` | listings, EUR/month, EUR/m², % | Group counts, medians, IQRs, and `meets_min_sample` (`n >= min_group_size`, default `5`). Missing DPE grades are reported separately and excluded from grade rows. |
| **Upfront move-in cost** | `summarize_upfront_move_in_costs` | EUR & months of rent | Complete cases only (`price_total_eur > 0` and observed rent + deposit + agency fees); unknown fees are never treated as zero and excluded rows are counted explicitly. |
| **Furnished vs. unfurnished & charges/amenities** | `compare_furnished_by_zone`, `summarize_charges_and_amenities` | EUR/m², %, score | Within-zone furnished vs. unfurnished comparison excluding unknown furnishing; separate observed-only (`charges_eur_source == "observed"`) vs. imputed charge summaries; amenity scores reported only where `amenities_known_count > 0`. |
| **Adjusted zone rent ANCOVA** | `fit_adjusted_zone_ancova`, `compute_adjusted_rent_gap` | EUR/month and % (95% CI) | HC3-robust OLS on `log(price_total_eur)` controlling for centered log-surface × urban zone, property type, furnishing, and DPE grade on complete cases. The gap is 100 * (rent A / rent B - 1). Its pointwise interval uses the joint HC3 covariance of the design-row difference at 45 surfaces between the type's 10th percentile (minimum 10 m²) and 90th percentile. |

| **DPE F/G share (energy-inefficient listings)** | `compute_dpe_fg_share` | %, listings | Numerator: advertisements with `dpe_class` in `{"F", "G"}` (case-insensitive, stripped). Denominator: advertisements with a known DPE grade (`A`-`G`). Missing/unrecognized grades are excluded from the denominator and reported separately (`missing_dpe_count`, `missing_dpe_share_pct`). `NaN` when no known grades exist. |
| **Portal counts & shares** | `summarize_by_portal` | listings, %, EUR/month, EUR/m² | Counts, share of validated advertisements (`source_site` in `Bienici`, `PAP`, `ParuVendu`), medians, IQRs, and `meets_min_sample`. Snapshot acquisition dates per portal come from `metadata.json`. |
| **Zone × property type cross-summary** | `summarize_zone_by_property_type` | listings, %, EUR/month, EUR/m² | Advertisement counts, `share_of_zone_pct` (denominator = all valid listings in that zone; `NaN` for empty zones), medians, and `meets_min_sample`. |
| **DPE × furnishing cross-summary** | `summarize_dpe_by_furnishing` | listings, %, EUR/month, EUR/m² | Advertisement counts, `share_of_dpe_grade_pct` (denominator = complete-case listings in that DPE grade), and medians. Rows missing DPE grade or furnishing status are excluded and counted in `excluded_missing_count`. |

## Frozen Snapshot Benchmark (`data/marseille_scraping_outputs/*.csv`)

Computed via the modular pipeline (`integrate_sources` -> `clean_listings` -> `impute_missing_charges` -> `build_enrichment_features` -> `validate_analysis_ready`):

- **Validated source-scoped listings**: `965` (`666` observed charges, `299` Random Forest imputed charges)
- **Headline medians**: `916.83` EUR/month rent | `21.18` EUR/m² | `49.0` m² surface
- **Rental affordability (`<= 800` EUR/month, all statuses)**: `344 / 965` (`35.65%`)
  - `1. Littoral sud (7e, 8e)`: `35 / 192` (`18.23%`), median `1258.00` EUR/month (`24.73` EUR/m²)
  - `2. Sud et Est (6e, 9e, 12e)`: `78 / 221` (`35.29%`), median `908.00` EUR/month (`20.83` EUR/m²)
  - `3. Centre et Timone (1er, 4e, 5e)`: `99 / 208` (`47.60%`), median `847.50` EUR/month (`22.22` EUR/m²)
  - `4. Euromed et Est (2e, 10e, 11e, 13e)`: `80 / 247` (`32.39%`), median `950.00` EUR/month (`19.36` EUR/m²)
  - `5. Nord et 3e (3e, 14e, 15e, 16e)`: `52 / 97` (`53.61%`), median `770.00` EUR/month (`17.57` EUR/m²)
- **Upfront move-in costs (complete cases only)**: `571 / 965` complete (`394` excluded with unknown deposit/fees), median `2563.00` EUR (`2.76` months of rent overall; `2.61` months unfurnished `n=185` vs. `3.29` months furnished `n=285`).
- **Adjusted zone ANCOVA (`Studio / T1`, `23 m²`, furnished, `DPE C`)**: `592` complete cases, `adjusted R² = 0.8313`.
