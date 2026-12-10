import numpy as np
import pandas as pd

from rentalmarketmarseille.config import load_config, load_enrichment_config
from rentalmarketmarseille.features import (
    add_dpe_and_amenity_features,
    add_financial_and_size_features,
    add_geographic_features,
    build_enrichment_features,
)
from rentalmarketmarseille.imputation import impute_missing_charges


def _sample_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source_site": ["bienici", "pap", "paruvendu"],
            "zipcode": ["13008", "13001", "13015"],
            "price_total_eur": [1000.0, 750.0, 600.0],
            "surface_m2": [50.0, 30.0, 40.0],
            "rooms": [2.0, 1.0, np.nan],
            "charges_eur": [100.0, 50.0, np.nan],
            "depot_garantie_eur": [900.0, np.nan, 550.0],
            "honoraires_eur": [650.0, 390.0, np.nan],
            "dpe_class": ["C", "G", pd.NA],
            "is_furnished": ["Oui", "Non", pd.NA],
            "has_elevator": ["Oui", pd.NA, pd.NA],
            "has_balcony_terrace": ["Non", "Oui", pd.NA],
            "has_parking": ["Oui", "Non", pd.NA],
            "latitude": [
                43.2700,
                48.8566,
                np.nan,
            ],  # valid Marseille, Paris outlier, missing
            "longitude": [5.3800, 2.3522, np.nan],
            "raw_text": [
                "Appartement entierement renove proche plage.",
                "Studio a renover centre ville.",
                "Appartement renove (menu site ParuVendu).",
            ],
        },
        index=[10, 20, 30],
    )


def test_financial_and_size_arithmetic_and_missingness():
    cfg = load_enrichment_config()
    df = _sample_rows()

    out = add_financial_and_size_features(df, cfg)

    assert out.index.equals(df.index)
    assert out["arrondissement"].tolist() == [8, 1, 15]
    assert list(out["property_type_label"].iloc[:2]) == ["T2", "Studio / T1"]
    assert pd.isna(out["property_type_label"].iloc[2])
    assert out["price_per_m2"].tolist() == [20.0, 25.0, 15.0]
    assert out["surface_per_room"].iloc[:2].tolist() == [25.0, 30.0]
    assert pd.isna(out["surface_per_room"].iloc[2])
    assert out["charges_share_pct"].iloc[:2].tolist() == [10.0, 6.7]
    assert pd.isna(out["charges_share_pct"].iloc[2])
    assert out["net_rent_eur"].iloc[:2].tolist() == [900.0, 700.0]
    assert pd.isna(out["net_rent_eur"].iloc[2])

    # Upfront move-in cost is computed only when rent, deposit, and fees are all known
    assert out["upfront_move_in_cost_eur"].iloc[0] == 2550.0
    assert pd.isna(out["upfront_move_in_cost_eur"].iloc[1])
    assert pd.isna(out["upfront_move_in_cost_eur"].iloc[2])


def test_geographic_zones_and_presence_vs_accuracy():
    cfg = load_enrichment_config()
    df = _sample_rows()

    out = add_geographic_features(df, cfg)

    assert out["urban_zone"].tolist() == [
        "1. Littoral sud (7e, 8e)",
        "3. Centre et Timone (1er, 4e, 5e)",
        "5. Nord et 3e (3e, 14e, 15e, 16e)",
    ]
    # Row 0: present & inside Marseille -> valid distance
    # Row 1: present (Paris) & outside Marseille bounds -> gps_was_missing=False, has_valid_gps=False, dist=NaN
    # Row 2: missing coordinates -> gps_was_missing=True, has_valid_gps=False, dist=NaN
    assert out["gps_was_missing"].tolist() == [False, False, True]
    assert out["has_exact_gps"].tolist() == [1, 1, 0]
    assert out["has_valid_gps"].tolist() == [True, False, False]
    assert pd.notna(out["dist_vieux_port_km"].iloc[0])
    assert out["dist_vieux_port_km"].iloc[0] > 0
    assert pd.isna(out["dist_vieux_port_km"].iloc[1])
    assert pd.isna(out["dist_vieux_port_km"].iloc[2])


def test_dpe_and_amenity_scores_preserve_unknowns():
    cfg = load_enrichment_config()
    df = _sample_rows()

    out = add_dpe_and_amenity_features(df, cfg)

    assert out["dpe_numeric"].iloc[:2].tolist() == [3.0, 7.0]
    assert pd.isna(out["dpe_numeric"].iloc[2])
    assert out["dpe_is_missing"].tolist() == [0, 0, 1]

    # Row 0: furnished=1, elevator=1, balcony=0, parking=1, renovated=1 -> 5 known, score=4.0
    # Row 1: furnished=0, elevator=NaN, balcony=1, parking=0, renovated=0 -> 4 known, score=1.0
    # Row 2: all unknown (ParuVendu text ignored) -> 0 known, score=NaN (never 0)
    assert out["amenities_known_count"].tolist() == [5, 4, 0]
    assert out["amenity_score"].iloc[:2].tolist() == [4.0, 1.0]
    assert pd.isna(out["amenity_score"].iloc[2])


def test_frozen_poc_dataset_matches_909_rows():
    """Verify enrichment reproduces the frozen 909-row PoC dataset deterministically."""
    project_cfg = load_config()
    enrichment_cfg = load_enrichment_config()
    if (
        not project_cfg.merged_path.is_file()
        or not project_cfg.analysis_ready_path.is_file()
    ):
        return

    merged = pd.read_csv(project_cfg.merged_path, dtype={"zipcode": "string"})
    expected = pd.read_csv(project_cfg.analysis_ready_path, dtype={"zipcode": "string"})

    # Apply the selective cleaning filters from the PoC before enrichment
    text = merged["raw_text"].fillna("").astype(str)
    seasonal = text.str.contains(
        r"\blocation\s+saisonni[eè]re\b|\bpar\s+nuit\b|\bnuit[eé]e?s?\b",
        case=False,
        regex=True,
    )
    not_seasonal = text.str.contains(
        r"\b(?:pas\s+de?|non)\s+location\s+saisonni[eè]re\b",
        case=False,
        regex=True,
    )
    seasonal = seasonal & ~not_seasonal & merged["source_site"].isin(["bienici", "pap"])
    in_range = merged["price_per_m2"].between(8, 45)
    clean = merged.loc[(~seasonal) & in_range].copy()

    bad_bedrooms = clean["bedrooms"].lt(0) | (
        clean["rooms"].notna() & clean["bedrooms"].gt(clean["rooms"])
    )
    clean.loc[bad_bedrooms, "bedrooms"] = np.nan

    bad_charges = (
        (clean["charges_eur"] < 0)
        | (clean["charges_eur"] > 400)
        | (clean["charges_eur"] >= 0.45 * clean["price_total_eur"])
    )
    clean.loc[bad_charges, "charges_eur"] = np.nan

    bad_deposit = (clean["depot_garantie_eur"] < 0) | (
        clean["depot_garantie_eur"] > 2.2 * clean["price_total_eur"]
    )
    bad_fees = (clean["honoraires_eur"] < 0) | (
        clean["honoraires_eur"] > 20 * clean["surface_m2"]
    )
    clean.loc[bad_deposit, "depot_garantie_eur"] = np.nan
    clean.loc[bad_fees & clean["source_site"].ne("pap"), "honoraires_eur"] = np.nan

    import re
    import unicodedata

    def _norm(val):
        if pd.isna(val):
            return ""
        s = unicodedata.normalize("NFKD", str(val).casefold())
        return "".join(ch for ch in s if not unicodedata.combining(ch))

    def _yes_no(val):
        return {
            "oui": "Oui",
            "non": "Non",
            "true": "Oui",
            "false": "Non",
            "1": "Oui",
            "0": "Non",
        }.get(_norm(val).strip(), pd.NA)

    for col in ("is_furnished", "has_elevator", "has_balcony_terrace", "has_parking"):
        clean[col] = clean[col].apply(_yes_no)

    p_pos = (
        r"\b(?:avec\s+(?:un\s+|une\s+)?(?:place\s+de\s+)?(?:parking|garage|box)"
        r"|place\s+de\s+parking\s+(?:privative?|incluse?|reservee?)"
        r"|garage\s+privatif|parking\s+(?:prive|privatif|inclus|reserve)"
        r"|box\s+(?:ferme|privatif))\b"
    )
    p_neg = (
        r"\b(?:sans|aucun(?:e)?|pas\s+de|absence\s+de)"
        r"\s+(?:place\s+de\s+)?(?:parking|garage|box)\b"
    )
    p_near = (
        r"\b(?:parking|garage|box)\s+"
        r"(?:a\s+proximite|proche|public|dans\s+la\s+rue)\b"
    )

    def _parking(val):
        s = re.sub(p_near, "", _norm(val))
        neg = bool(re.search(p_neg, s))
        pos = bool(re.search(p_pos, re.sub(p_neg, "", s)))
        if pos and neg:
            return pd.NA
        if neg:
            return "Non"
        if pos:
            return "Oui"
        return pd.NA

    safe_sites = clean["source_site"].isin(["bienici", "pap"])
    parking_text = clean["raw_text"].apply(_parking)
    missing_parking = clean["has_parking"].isna() & safe_sites & parking_text.notna()
    clean.loc[missing_parking, "has_parking"] = parking_text[missing_parking]

    imputed = impute_missing_charges(clean, enrichment_cfg)
    enriched = build_enrichment_features(imputed, enrichment_cfg)
    enriched = enriched.sort_values(["zipcode", "price_total_eur"]).reset_index(
        drop=True
    )

    assert len(enriched) == len(expected) == 909
    assert int(enriched["charges_eur_estimated"].sum()) == int(
        expected["charges_eur_estimated"].sum()
    )
    for col in (
        "arrondissement",
        "dpe_is_missing",
        "amenities_known_count",
        "has_exact_gps",
    ):
        assert (enriched[col].astype(int) == expected[col].astype(int)).all()
    for col in (
        "charges_eur",
        "price_per_m2",
        "surface_per_room",
        "charges_share_pct",
        "net_rent_eur",
        "upfront_move_in_cost_eur",
        "dpe_numeric",
        "dist_vieux_port_km",
        "amenity_score",
    ):
        np.testing.assert_allclose(
            enriched[col].to_numpy(dtype=float),
            expected[col].to_numpy(dtype=float),
            rtol=1e-6,
            atol=1e-6,
            equal_nan=True,
        )
