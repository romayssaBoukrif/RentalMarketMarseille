"""Missing-charge imputation with 5-fold CV comparison and explicit fallback policy.

Fallback Policy
---------------
1. Observed values are never overwritten: rows with non-null ``charges_eur``
   retain their exact value, ``charges_eur_estimated = False``, and
   ``charges_eur_source = "observed"``.
2. Models fit strictly on rows with known ``charges_eur`` and ``surface_m2 > 0``.
3. Insufficient training data: if fewer than ``settings.min_train_rows`` valid
   known rows are available, imputation is skipped cleanly—missing charges stay
   ``NaN``, ``charges_eur_estimated = False``, and ``charges_eur_source = "missing"``.
4. Model fallback: if ``method == "random_forest"`` is requested when known rows
   are fewer than ``2 * settings.rf_min_samples_leaf`` (or if fitting fails),
   the imputer falls back to the deterministic ``"median"`` rate method.
5. Prediction sanity bounds: any predicted charge that is non-finite, negative
   (``< 0``), or at/above ``min(settings.max_charges_eur,
   settings.max_charges_share * price_total_eur)`` is rejected and kept ``NaN``
   with ``charges_eur_estimated = False`` and ``charges_eur_source = "missing"``.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import EnrichmentSettings, load_enrichment_config


@dataclass(frozen=True)
class CVComparisonResult:
    """Five-fold cross-validation MAE comparison between Median and Random Forest."""

    fold_errors: pd.DataFrame
    median_mae_mean: float
    median_mae_std: float
    rf_mae_mean: float
    rf_mae_std: float
    recommended_method: str
    n_known_rows: int


def _build_rf_pipeline(settings: EnrichmentSettings) -> Pipeline:
    """Build the deterministic Random Forest regression pipeline from settings."""
    num_cols = list(settings.numeric_features)
    cat_cols = list(settings.categorical_features)
    preprocessing = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    return make_pipeline(
        preprocessing,
        RandomForestRegressor(
            n_estimators=settings.rf_n_estimators,
            min_samples_leaf=settings.rf_min_samples_leaf,
            random_state=settings.random_seed,
        ),
    )


def _prepare_features(
    frame: pd.DataFrame, settings: EnrichmentSettings
) -> pd.DataFrame:
    """Extract and coerce feature columns without mutating the caller's frame."""
    num_cols = list(settings.numeric_features)
    cat_cols = list(settings.categorical_features)
    features = pd.DataFrame(index=frame.index)
    for col in num_cols:
        features[col] = (
            pd.to_numeric(frame[col], errors="coerce")
            if col in frame.columns
            else np.nan
        )
    for col in cat_cols:
        if col in frame.columns:
            features[col] = frame[col].fillna("Unknown").astype(str)
        else:
            features[col] = "Unknown"
    return features


def _predict_median_rates(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_target: pd.DataFrame,
    min_zipcode_samples: int,
) -> pd.Series:
    """Predict charges from per-zipcode median €/m² rates with global median fallback."""
    train_rates = y_train / X_train["surface_m2"]
    global_median_rate = float(train_rates.median())
    if "zipcode" in X_train.columns and "zipcode" in X_target.columns:
        stats = train_rates.groupby(X_train["zipcode"]).agg(["count", "median"])
        local_medians = stats["median"].where(stats["count"] >= min_zipcode_samples)
        rates = X_target["zipcode"].map(local_medians).fillna(global_median_rate)
    else:
        rates = pd.Series(global_median_rate, index=X_target.index)
    return X_target["surface_m2"] * rates


def compare_charge_imputers(
    df: pd.DataFrame, settings: EnrichmentSettings | None = None
) -> CVComparisonResult:
    """Compare Median and Random Forest charge imputers via 5-fold cross-validation."""
    cfg = settings or load_enrichment_config()
    known_mask = df["charges_eur"].notna() & (
        pd.to_numeric(df["surface_m2"], errors="coerce") > 0
    )
    known = df.loc[known_mask].copy()
    if len(known) < cfg.min_train_rows:
        raise ValueError(
            f"Insufficient known rows ({len(known)}) for {cfg.cv_splits}-fold CV; "
            f"at least {cfg.min_train_rows} required."
        )

    X = _prepare_features(known, cfg)
    y = pd.to_numeric(known["charges_eur"], errors="coerce")

    kf = KFold(n_splits=cfg.cv_splits, shuffle=True, random_state=cfg.random_seed)
    median_errors: list[float] = []
    rf_errors: list[float] = []

    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        median_pred = _predict_median_rates(
            X_train, y_train, X_test, cfg.min_zipcode_samples
        )
        median_errors.append(float(mean_absolute_error(y_test, median_pred)))

        rf = _build_rf_pipeline(cfg)
        rf.fit(X_train, y_train)
        rf_pred = rf.predict(X_test)
        rf_errors.append(float(mean_absolute_error(y_test, rf_pred)))

    fold_df = pd.DataFrame({"Median": median_errors, "Random Forest": rf_errors})
    med_mean = float(fold_df["Median"].mean())
    med_std = float(fold_df["Median"].std())
    rf_mean = float(fold_df["Random Forest"].mean())
    rf_std = float(fold_df["Random Forest"].std())
    recommended = "random_forest" if rf_mean <= med_mean else "median"

    return CVComparisonResult(
        fold_errors=fold_df,
        median_mae_mean=med_mean,
        median_mae_std=med_std,
        rf_mae_mean=rf_mean,
        rf_mae_std=rf_std,
        recommended_method=recommended,
        n_known_rows=len(known),
    )


def impute_missing_charges(
    df: pd.DataFrame,
    settings: EnrichmentSettings | None = None,
    *,
    method: str | None = None,
) -> pd.DataFrame:
    """Impute missing ``charges_eur`` values while preserving observed rows and metadata.

    Parameters
    ----------
    df:
        Cleaned listings DataFrame containing ``charges_eur``, ``surface_m2``, and
        ``price_total_eur``.
    settings:
        Optional :class:`EnrichmentSettings`; defaults to ``load_enrichment_config()``.
    method:
        ``"random_forest"`` or ``"median"``. Defaults to ``settings.default_method``.

    Returns
    -------
    pd.DataFrame
        A copy of ``df`` with imputed ``charges_eur`` (where valid), boolean
        ``charges_eur_estimated``, and string ``charges_eur_source`` metadata.
    """
    cfg = settings or load_enrichment_config()
    chosen_method = method or cfg.default_method
    if chosen_method not in ("random_forest", "median"):
        raise ValueError(
            f"Unsupported imputation method {chosen_method!r}; "
            "choose 'random_forest' or 'median'."
        )

    result = df.copy()
    charges = pd.to_numeric(result["charges_eur"], errors="coerce")
    surface = pd.to_numeric(result["surface_m2"], errors="coerce")
    price_total = pd.to_numeric(result["price_total_eur"], errors="coerce")

    observed_mask = charges.notna()
    result["charges_eur"] = charges
    result["charges_eur_estimated"] = False
    result["charges_eur_source"] = np.where(observed_mask, "observed", "missing")

    known_mask = observed_mask & surface.gt(0)
    missing_mask = (~observed_mask) & surface.gt(0) & price_total.gt(0)

    if not missing_mask.any() or int(known_mask.sum()) < cfg.min_train_rows:
        return result

    X_known = _prepare_features(result.loc[known_mask], cfg)
    y_known = charges.loc[known_mask]
    X_missing = _prepare_features(result.loc[missing_mask], cfg)

    effective_method = chosen_method
    if (
        effective_method == "random_forest"
        and len(X_known) < 2 * cfg.rf_min_samples_leaf
    ):
        effective_method = "median"

    if effective_method == "median":
        raw_preds = _predict_median_rates(
            X_known, y_known, X_missing, cfg.min_zipcode_samples
        )
    else:
        try:
            rf = _build_rf_pipeline(cfg)
            rf.fit(X_known, y_known)
            raw_preds = pd.Series(rf.predict(X_missing), index=X_missing.index)
        except (ValueError, RuntimeError):
            effective_method = "median"
            raw_preds = _predict_median_rates(
                X_known, y_known, X_missing, cfg.min_zipcode_samples
            )

    predictions = pd.to_numeric(raw_preds, errors="coerce").round()
    upper_bound = np.minimum(
        cfg.max_charges_eur,
        cfg.max_charges_share * price_total.loc[missing_mask],
    )
    valid = (
        predictions.notna()
        & np.isfinite(predictions)
        & predictions.ge(0)
        & predictions.lt(upper_bound)
    )
    valid_idx = predictions.index[valid]

    if len(valid_idx) > 0:
        result.loc[valid_idx, "charges_eur"] = predictions.loc[valid_idx]
        result.loc[valid_idx, "charges_eur_estimated"] = True
        result.loc[valid_idx, "charges_eur_source"] = f"imputed_{effective_method}"

    return result
