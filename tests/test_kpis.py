"""Hand-made deterministic unit tests for rentalmarketmarseille.kpis (#14)."""

import math

import numpy as np
import pandas as pd
import pytest

from rentalmarketmarseille.kpis import (
    ZONE_ORDER,
    compare_furnished_by_zone,
    compute_affordability,
    compute_budget_affordability_by_zone,
    compute_dpe_fg_share,
    compute_headline_kpis,
    fit_adjusted_zone_ancova,
    summarize_by_arrondissement,
    summarize_by_portal,
    summarize_by_property_type,
    summarize_by_surface_band,
    summarize_by_zone,
    summarize_charges_and_amenities,
    summarize_dpe_by_furnishing,
    summarize_dpe_distribution,
    summarize_upfront_move_in_costs,
    summarize_zone_by_property_type,
)


def _handmade_df() -> pd.DataFrame:
    """Create a small deterministic dataset with known exact medians and ratios."""
    return pd.DataFrame(
        [
            {
                "source_site": "Bienici",
                "listing_id": "b1",
                "url": "https://example.test/b1",
                "price_total_eur": 500.0,
                "surface_m2": 25.0,
                "price_per_m2": 20.0,
                "arrondissement": 1,
                "urban_zone": "3. Centre et Timone (1er, 4e, 5e)",
                "property_type_label": "Studio / T1",
                "is_furnished_binary": 1.0,
                "dpe_class": "C",
                "charges_eur": 40.0,
                "charges_share_pct": 8.0,
                "charges_eur_source": "observed",
                "upfront_move_in_cost_eur": 1250.0,  # 2.5 months
                "amenities_known_count": 3,
                "amenity_score": 2.0,
            },
            {
                "source_site": "PAP",
                "listing_id": None,
                "url": "https://example.test/p1",
                "price_total_eur": 700.0,
                "surface_m2": 28.0,
                "price_per_m2": 25.0,
                "arrondissement": 1,
                "urban_zone": "3. Centre et Timone (1er, 4e, 5e)",
                "property_type_label": "T2",
                "is_furnished_binary": 0.0,
                "dpe_class": "D",
                "charges_eur": 60.0,
                "charges_share_pct": 8.57,
                "charges_eur_source": "imputed_random_forest",
                "upfront_move_in_cost_eur": 1400.0,  # 2.0 months
                "amenities_known_count": 2,
                "amenity_score": 1.0,
            },
            {
                "source_site": "ParuVendu",
                "listing_id": None,
                "url": "https://example.test/pv1",
                "price_total_eur": 900.0,
                "surface_m2": 30.0,
                "price_per_m2": 30.0,
                "arrondissement": 8,
                "urban_zone": "1. Littoral sud (7e, 8e)",
                "property_type_label": "T2",
                "is_furnished_binary": np.nan,  # unknown furnishing status
                "dpe_class": None,  # missing DPE
                "charges_eur": np.nan,
                "charges_share_pct": np.nan,
                "charges_eur_source": "missing",
                "upfront_move_in_cost_eur": np.nan,  # unknown fees -> excluded from upfront
                "amenities_known_count": 0,
                "amenity_score": np.nan,
            },
        ]
    )


def test_headline_kpis_and_boundary_inclusive_affordability_without_mutation() -> None:
    df = _handmade_df()
    snapshot = df.copy(deep=True)

    # Rents: 500, 700, 900 -> median 700
    # Price/mÂ²: 20, 25, 30 -> median 25 (median of ratios != ratio of medians 700/28)
    # Budget 700 (boundary inclusive) -> 2 of 3 = 66.67%
    kpis = compute_headline_kpis(df, budget_eur=700.0, furnishing="all")

    assert kpis.listing_count == 3
    assert kpis.median_rent_eur == pytest.approx(700.0)
    assert kpis.median_price_per_m2 == pytest.approx(25.0)
    assert kpis.median_surface_m2 == pytest.approx(28.0)
    assert kpis.eligible_budget_count == 3
    assert kpis.affordable_count == 2
    assert kpis.affordability_pct == pytest.approx(200.0 / 3.0, abs=0.01)

    # Input DataFrame must never be mutated
    pd.testing.assert_frame_equal(df, snapshot)


def test_furnishing_filters_empty_groups_and_true_zero_affordability() -> None:
    df = _handmade_df()

    # Furnished filter: only row 0 (500 EUR) is known furnished; unknown row 2 excluded
    furn = compute_affordability(df, budget_eur=600.0, furnishing="furnished")
    assert furn.eligible_count == 1
    assert furn.affordable_count == 1
    assert furn.affordability_pct == pytest.approx(100.0)

    # Unfurnished filter with low budget -> true zero affordability (0.0%, NOT NaN)
    unfurn_zero = compute_affordability(df, budget_eur=400.0, furnishing="unfurnished")
    assert unfurn_zero.eligible_count == 1
    assert unfurn_zero.affordable_count == 0
    assert unfurn_zero.affordability_pct == pytest.approx(0.0)

    # Empty geographic slice -> undefined (NaN), NOT 0.0%
    empty_zone = compute_affordability(
        df, budget_eur=800.0, urban_zone="5. Nord et 3e (3e, 14e, 15e, 16e)"
    )
    assert empty_zone.eligible_count == 0
    assert math.isnan(empty_zone.affordability_pct)


def test_zone_budget_composition_preserves_zone_denominator() -> None:
    df = _handmade_df()
    # In Centre & Timone (2 listings: 500 Studio, 700 T2), at budget 600:
    # Studio share = 1/2 = 50%, T2 share = 0/2 = 0%, Over-budget share = 1/2 = 50%.
    comp = compute_budget_affordability_by_zone(df, budget_eur=600.0, furnishing="all")
    assert len(comp) == len(ZONE_ORDER)

    centre = comp.loc[comp["urban_zone"] == "3. Centre et Timone (1er, 4e, 5e)"].iloc[0]
    assert centre["eligible_zone_count"] == 2
    assert centre["affordable_studio_t1_pct"] == pytest.approx(50.0)
    assert centre["affordable_t2_pct"] == pytest.approx(0.0)
    assert centre["over_budget_pct"] == pytest.approx(50.0)

    # Empty zone has NaN percentages rather than 0.0%
    nord = comp.loc[comp["urban_zone"] == "5. Nord et 3e (3e, 14e, 15e, 16e)"].iloc[0]
    assert nord["eligible_zone_count"] == 0
    assert math.isnan(nord["affordability_pct"])


def test_group_summaries_dpe_and_upfront_costs_handle_missing_values() -> None:
    df = _handmade_df()

    zones_df = summarize_by_zone(df, budget_eur=700.0, min_group_size=2)
    centre_row = zones_df.loc[
        zones_df["urban_zone"] == "3. Centre et Timone (1er, 4e, 5e)"
    ].iloc[0]
    assert centre_row["listing_count"] == 2
    assert bool(centre_row["meets_min_sample"]) is True
    assert centre_row["median_rent_eur"] == pytest.approx(600.0)

    littoral_row = zones_df.loc[
        zones_df["urban_zone"] == "1. Littoral sud (7e, 8e)"
    ].iloc[0]
    assert littoral_row["listing_count"] == 1
    assert bool(littoral_row["meets_min_sample"]) is False

    arr_df = summarize_by_arrondissement(df)
    assert len(arr_df) == 16
    assert int(arr_df.loc[arr_df["arrondissement"] == 1, "listing_count"].iloc[0]) == 2

    ptype_df = summarize_by_property_type(df)
    assert (
        int(
            ptype_df.loc[ptype_df["property_type_label"] == "T2", "listing_count"].iloc[
                0
            ]
        )
        == 2
    )

    bands_df = summarize_by_surface_band(df)
    assert (
        int(bands_df.loc[bands_df["surface_band"] == "<=25", "listing_count"].iloc[0])
        == 1
    )
    assert (
        int(bands_df.loc[bands_df["surface_band"] == "25-40", "listing_count"].iloc[0])
        == 2
    )

    dpe_df, missing_dpe = summarize_dpe_distribution(df)
    assert missing_dpe == 1
    assert int(dpe_df.loc[dpe_df["dpe_grade"] == "C", "listing_count"].iloc[0]) == 1
    assert dpe_df.loc[dpe_df["dpe_grade"] == "C", "share_of_graded_pct"].iloc[
        0
    ] == pytest.approx(50.0)

    overall_upfront, upfront_by_furn = summarize_upfront_move_in_costs(
        df, min_group_size=1
    )
    assert overall_upfront["eligible_complete_count"] == 2
    assert overall_upfront["excluded_missing_count"] == 1
    assert overall_upfront["median_upfront_eur"] == pytest.approx(1325.0)
    assert overall_upfront["median_rent_months"] == pytest.approx(2.25)
    assert len(upfront_by_furn) == 2

    furn_comp = compare_furnished_by_zone(df, min_group_size=1)
    centre_comp = furn_comp.loc[
        furn_comp["urban_zone"] == "3. Centre et Timone (1er, 4e, 5e)"
    ].iloc[0]
    assert centre_comp["n_unfurnished"] == 1
    assert centre_comp["n_furnished"] == 1
    assert centre_comp["furnished_ppm2_premium_pct"] == pytest.approx(-20.0)

    charges_summary = summarize_charges_and_amenities(df)
    assert charges_summary["observed_charges_count"] == 1
    assert charges_summary["imputed_charges_count"] == 1
    assert charges_summary["missing_charges_count"] == 1
    assert charges_summary["median_observed_charges_eur"] == pytest.approx(40.0)
    assert charges_summary["amenities_known_listings_count"] == 2
    assert charges_summary["amenities_unknown_listings_count"] == 1
    assert charges_summary["median_amenity_score"] == pytest.approx(1.5)


def test_adjusted_zone_ancova_returns_positive_estimates_and_cis() -> None:
    rng = np.random.default_rng(42)
    rows = []
    idx = 0
    for zone in ZONE_ORDER:
        for ptype in ("Studio / T1", "T2", "T3", "T4+"):
            for dpe in ("C", "D", "E"):
                furn = float(idx % 2)
                surface = 22.0 + ((idx * 7) % 5) * 14.0
                base = 520.0 + surface * 11.5 + (60.0 if furn else 0.0)
                noise = float(rng.normal(0.0, 15.0))
                rows.append(
                    {
                        "price_total_eur": round(base + noise, 2),
                        "surface_m2": surface,
                        "urban_zone": zone,
                        "property_type_label": ptype,
                        "is_furnished_binary": furn,
                        "dpe_class": dpe,
                    }
                )
                idx += 1
    df = pd.DataFrame(rows)
    preds, diag = fit_adjusted_zone_ancova(df)
    assert len(preds) == len(ZONE_ORDER)
    assert diag["complete_cases"] == 60
    assert (preds["adjusted_rent_eur"] > 0).all()
    assert (preds["ci_95_lower_eur"] <= preds["adjusted_rent_eur"]).all()
    assert (preds["adjusted_rent_eur"] <= preds["ci_95_upper_eur"]).all()


def test_empty_dataframe_and_negative_budget_edge_cases() -> None:
    """Verify empty inputs return undefined shares and negative budgets are rejected."""
    empty = pd.DataFrame(columns=["price_total_eur", "surface_m2", "price_per_m2"])
    headline = compute_headline_kpis(empty, budget_eur=800.0)
    assert headline.listing_count == 0
    assert headline.eligible_budget_count == 0
    assert headline.affordable_count == 0
    assert np.isnan(headline.median_rent_eur)
    assert np.isnan(headline.affordability_pct)
    with pytest.raises(ValueError, match="budget_eur"):
        compute_headline_kpis(empty, budget_eur=-1.0)


def test_dpe_fg_share_and_missing_coverage() -> None:
    df = _handmade_df()
    # Rows: C, D, None -> 0 F/G out of 2 known = 0.0%; missing = 1/3 = 33.33%
    res = compute_dpe_fg_share(df, min_group_size=2)
    assert res["total_listings"] == 3
    assert res["known_dpe_count"] == 2
    assert res["fg_count"] == 0
    assert res["fg_share_of_known_pct"] == pytest.approx(0.0)
    assert res["missing_dpe_count"] == 1
    assert res["missing_dpe_share_pct"] == pytest.approx(100.0 / 3.0, abs=0.01)
    assert res["meets_min_sample"] is True

    # Add an F and a lowercase g -> 2 F/G out of 4 known = 50.0%
    extra = df.iloc[[0, 1]].copy()
    extra["dpe_class"] = ["F", "g"]
    res_fg = compute_dpe_fg_share(pd.concat([df, extra], ignore_index=True))
    assert res_fg["known_dpe_count"] == 4
    assert res_fg["fg_count"] == 2
    assert res_fg["fg_share_of_known_pct"] == pytest.approx(50.0)

    # All-missing DPE -> fg_share is NaN, missing_share is 100.0%
    all_missing = df.copy()
    all_missing["dpe_class"] = None
    res_miss = compute_dpe_fg_share(all_missing)
    assert res_miss["known_dpe_count"] == 0
    assert math.isnan(res_miss["fg_share_of_known_pct"])
    assert res_miss["missing_dpe_share_pct"] == pytest.approx(100.0)


def test_portal_defaults_match_pipeline_identifiers() -> None:
    df = _handmade_df()
    df["source_site"] = ["bienici", "pap", "bienici"]
    before = df.copy(deep=True)
    summary = summarize_by_portal(df)
    assert summary["source_site"].tolist() == ["bienici", "pap", "paruvendu"]
    assert summary["listing_count"].tolist() == [2, 1, 0]
    assert summary["share_of_listings_pct"].tolist() == [66.67, 33.33, 0.0]
    assert summary["median_rent_eur"].iloc[0] == 700
    pd.testing.assert_frame_equal(df, before)


def test_portal_and_cross_group_summaries() -> None:
    df = _handmade_df()

    portals_df = summarize_by_portal(df, budget_eur=700.0, min_group_size=1)
    assert len(portals_df) == 3
    assert int(portals_df["listing_count"].sum()) == 3
    bienici = portals_df.loc[portals_df["source_site"] == "bienici"].iloc[0]
    assert bienici["listing_count"] == 1
    assert bienici["share_of_listings_pct"] == pytest.approx(100.0 / 3.0, abs=0.01)

    zone_ptype = summarize_zone_by_property_type(df, min_group_size=1)
    assert len(zone_ptype) == len(ZONE_ORDER) * 4
    centre_t1 = zone_ptype.loc[
        (zone_ptype["urban_zone"] == "3. Centre et Timone (1er, 4e, 5e)")
        & (zone_ptype["property_type_label"] == "Studio / T1")
    ].iloc[0]
    assert centre_t1["listing_count"] == 1
    assert centre_t1["share_of_zone_pct"] == pytest.approx(50.0)

    # Empty zone in cross-tab -> NaN share rather than 0.0%
    nord_t1 = zone_ptype.loc[
        (zone_ptype["urban_zone"] == "5. Nord et 3e (3e, 14e, 15e, 16e)")
        & (zone_ptype["property_type_label"] == "Studio / T1")
    ].iloc[0]
    assert nord_t1["listing_count"] == 0
    assert math.isnan(nord_t1["share_of_zone_pct"])

    dpe_furn, excluded = summarize_dpe_by_furnishing(df, min_group_size=1)
    assert excluded == 1  # row 2 has missing DPE and furnishing
    assert len(dpe_furn) == 7 * 2
    c_furn = dpe_furn.loc[
        (dpe_furn["dpe_grade"] == "C") & (dpe_furn["furnishing_status"] == "Furnished")
    ].iloc[0]
    assert c_furn["listing_count"] == 1
    assert c_furn["share_of_dpe_grade_pct"] == pytest.approx(100.0)


def test_new_kpi_functions_on_empty_dataframe() -> None:
    empty = pd.DataFrame(
        columns=[
            "source_site",
            "price_total_eur",
            "surface_m2",
            "price_per_m2",
            "urban_zone",
            "property_type_label",
            "dpe_class",
            "is_furnished_binary",
        ]
    )
    fg = compute_dpe_fg_share(empty)
    assert fg["total_listings"] == 0
    assert math.isnan(fg["fg_share_of_known_pct"])
    assert math.isnan(fg["missing_dpe_share_pct"])

    portals_df = summarize_by_portal(empty)
    assert int(portals_df["listing_count"].sum()) == 0
    assert portals_df["share_of_listings_pct"].isna().all()

    zone_ptype = summarize_zone_by_property_type(empty)
    assert int(zone_ptype["listing_count"].sum()) == 0
    assert zone_ptype["share_of_zone_pct"].isna().all()

    dpe_furn, excluded = summarize_dpe_by_furnishing(empty)
    assert excluded == 0
    assert int(dpe_furn["listing_count"].sum()) == 0
