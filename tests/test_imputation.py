from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from rentalmarketmarseille.config import load_enrichment_config
from rentalmarketmarseille.imputation import (
    CVComparisonResult,
    compare_charge_imputers,
    impute_missing_charges,
)


def _synthetic_listings(n_known: int = 30, n_missing: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    surfaces = rng.uniform(20.0, 90.0, size=n_known + n_missing).round(1)
    prices = (surfaces * rng.uniform(16.0, 24.0, size=n_known + n_missing)).round(0)
    rooms = np.clip(np.round(surfaces / 22.0), 1, 5)
    zipcodes = rng.choice(
        ["13001", "13006", "13008", "13013"], size=n_known + n_missing
    )
    sites = rng.choice(["bienici", "pap", "paruvendu"], size=n_known + n_missing)

    charges = np.round(surfaces * 1.4 + rng.normal(0, 4.0, size=n_known + n_missing), 0)
    charges = np.clip(charges, 15.0, 250.0)
    charges[n_known:] = np.nan

    return pd.DataFrame(
        {
            "source_site": sites,
            "zipcode": zipcodes,
            "surface_m2": surfaces,
            "price_total_eur": prices,
            "rooms": rooms,
            "charges_eur": charges,
        }
    )


def test_observed_charges_are_never_overwritten():
    cfg = load_enrichment_config()
    df = _synthetic_listings(n_known=25, n_missing=5)
    observed_before = df.loc[df["charges_eur"].notna(), "charges_eur"].copy()

    out = impute_missing_charges(df, cfg, method="random_forest")

    assert len(out) == len(df)
    assert out.index.equals(df.index)
    pd.testing.assert_series_equal(
        out.loc[observed_before.index, "charges_eur"], observed_before
    )
    assert not out.loc[observed_before.index, "charges_eur_estimated"].any()
    assert (out.loc[observed_before.index, "charges_eur_source"] == "observed").all()
    assert out.loc[df["charges_eur"].isna(), "charges_eur_estimated"].all()
    assert (
        out.loc[df["charges_eur"].isna(), "charges_eur_source"]
        == "imputed_random_forest"
    ).all()


@pytest.mark.parametrize("method", ["random_forest", "median"])
def test_imputation_is_deterministic(method: str):
    cfg = load_enrichment_config()
    df = _synthetic_listings(n_known=30, n_missing=8)

    first = impute_missing_charges(df, cfg, method=method)
    second = impute_missing_charges(df, cfg, method=method)

    pd.testing.assert_frame_equal(first, second)


def test_impossible_predictions_are_rejected_and_left_missing():
    cfg = load_enrichment_config()
    df = _synthetic_listings(n_known=20, n_missing=2)
    # Force an ultra-low rent on one missing row so 0.45 * price_total_eur < predicted charges
    idx_low_rent = df.index[-2]
    df.loc[idx_low_rent, "surface_m2"] = 85.0
    df.loc[idx_low_rent, "price_total_eur"] = (
        40.0  # 45% cap = 18 EUR, well below ~120 EUR
    )

    out = impute_missing_charges(df, cfg, method="median")

    assert pd.isna(out.loc[idx_low_rent, "charges_eur"])
    assert bool(out.loc[idx_low_rent, "charges_eur_estimated"]) is False
    assert out.loc[idx_low_rent, "charges_eur_source"] == "missing"

    # Valid imputed predictions stay strictly within configured bounds
    imputed = out.loc[out["charges_eur_estimated"]]
    assert (imputed["charges_eur"] >= 0).all()
    assert (imputed["charges_eur"] < cfg.max_charges_eur).all()
    assert (
        imputed["charges_eur"] < cfg.max_charges_share * imputed["price_total_eur"]
    ).all()


def test_insufficient_training_data_fallback_leaves_missing_untouched():
    cfg = replace(load_enrichment_config(), min_train_rows=15)
    df = _synthetic_listings(n_known=8, n_missing=4)

    out = impute_missing_charges(df, cfg, method="random_forest")

    assert out["charges_eur"].isna().sum() == 4
    assert not out["charges_eur_estimated"].any()
    assert (out.loc[out["charges_eur"].isna(), "charges_eur_source"] == "missing").all()


def test_five_fold_cv_comparison_returns_reproducible_metrics():
    cfg = load_enrichment_config()
    df = _synthetic_listings(n_known=35, n_missing=0)

    res1 = compare_charge_imputers(df, cfg)
    res2 = compare_charge_imputers(df, cfg)

    assert isinstance(res1, CVComparisonResult)
    assert len(res1.fold_errors) == cfg.cv_splits
    assert res1.n_known_rows == 35
    assert res1.recommended_method in ("random_forest", "median")
    pd.testing.assert_frame_equal(res1.fold_errors, res2.fold_errors)
