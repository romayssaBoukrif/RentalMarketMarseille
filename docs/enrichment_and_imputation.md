# Missing-Charge Imputation & Feature Enrichment (Issues #9 & #10)

## 1. Modular Architecture & Configuration

All tunable parameters, geographic bounds, reference coordinates, and exploratory zone mappings live in `config.toml` and are validated by `rentalmarketmarseille.config.EnrichmentSettings`:

- **`src/rentalmarketmarseille/imputation.py` (Issue #9):** Preprocessing missing-charge imputation (`median` ?/m? rate vs. `random_forest` regressor), 5-fold CV benchmarking, fallback rules, and source provenance metadata (`charges_eur_estimated`, `charges_eur_source`).
- **`src/rentalmarketmarseille/features.py` (Issue #10):** Deterministic row-level feature engineering independent of imputation internals (`arrondissement`, `property_type_label`, `price_per_m2`, `surface_per_room`, `charges_share_pct`, `net_rent_eur`, `upfront_move_in_cost_eur`, `urban_zone`, GPS presence vs. accuracy flags, `dist_vieux_port_km`, `dpe_numeric`, `dpe_is_missing`, and amenity scores).
- **Separate unit test suites:** `tests/test_imputation.py` and `tests/test_features.py`.

---

## 2. Missing-Charge Imputation & 5-Fold CV Comparison (#9)

### Cross-Validation Benchmark (Frozen Observed Dataset, $n = 659$)

Using the shared 5-fold split (`KFold(n_splits=5, shuffle=True, random_state=42)`):

| Imputation Method | 5-Fold Mean MAE (?) | Std Dev (?) | Notes |
| :--- | :---: | :---: | :--- |
| **Per-zipcode Median ?/m?** (`min_zipcode_samples = 5`, else global median rate) | **41.02** | 2.62 | Fast deterministic baseline |
| **Random Forest Regressor** (`n_estimators = 100`, `min_samples_leaf = 3`, `random_state = 42`) | **37.90** | 4.18 | Selected default (`imputation.default_method = "random_forest"`) |

### Explicit Fallback & Provenance Policy

1. **Observed values preserved:** Existing non-null `charges_eur` rows are never modified (`charges_eur_estimated = False`, `charges_eur_source = "observed"`).
2. **Strict training subset:** Models fit exclusively on rows with observed `charges_eur` and `surface_m2 > 0`.
3. **Insufficient training data:** When fewer than `imputation.min_train_rows` (default `10`) valid rows are available, imputation is skipped cleanly?missing charges stay `NaN`, `charges_eur_estimated = False`, and `charges_eur_source = "missing"`.
4. **Model fallback:** If `random_forest` is selected when known rows are fewer than `2 * rf_min_samples_leaf` (or if fitting fails), the pipeline automatically falls back to the deterministic `median` rate imputer.
5. **Sanity bounds:** Any prediction that is non-finite, `< 0`, or `>= min(400.0, 0.45 * price_total_eur)` is rejected and left `NaN` (`charges_eur_estimated = False`, `charges_eur_source = "missing"`).

---

## 3. Feature Semantics & Frozen PoC Comparison (#10)

### Key Design Guarantees

- **No zero-filling of unknown fees:** `upfront_move_in_cost_eur = price_total_eur + depot_garantie_eur + honoraires_eur` propagates `NaN` whenever deposit or agency fees are missing.
- **Coordinate presence vs. geographic accuracy:**
  - `gps_was_missing` (`bool`) and `has_exact_gps` (`int`, legacy compatibility) indicate whether raw `latitude` and `longitude` values are present.
  - `has_valid_gps` (`bool`) checks whether coordinates lie inside the configured Marseille bounding box (`lat ? [43.15, 43.43]`, `lon ? [5.25, 5.65]`). `dist_vieux_port_km` is computed via Haversine distance to Vieux-Port (`43.2951, 5.3744`) **only** when `has_valid_gps` is `True`.
- **Amenity score unknown preservation:** Individual binary indicators (`is_furnished_binary`, `has_elevator_binary`, `has_balcony_terrace_binary`, `has_parking_binary`, `is_renovated`) map only explicit `Oui`/`Non` (or verified description keywords on trusted sources, excluding `paruvendu` full-page navigation text) to `1.0`/`0.0` and keep unknowns as `NaN`. `amenity_score` uses `sum(axis=1, min_count=1)` so listings with `amenities_known_count == 0` remain `NaN` rather than `0`.

### Frozen PoC Verification (`909` Rows)

Running `impute_missing_charges` followed by `build_enrichment_features` on the filtered `marseille_merged.csv` dataset reproduces all **909 rows** of `data/marseille_cleaning_outputs/marseille_analysis_ready.csv` with **zero discrepancies** (`250` imputed charges, `659` observed charges, exact match on every financial, geographic, DPE, and amenity column, verified in `tests/test_features.py::test_frozen_poc_dataset_matches_909_rows`).
