from pathlib import Path

import pytest

from rentalmarketmarseille.config import ParuvenduSettings, load_paruvendu_config


def test_load_default_paruvendu_config():
    settings = load_paruvendu_config()
    assert isinstance(settings, ParuvenduSettings)
    assert settings.base_url == "https://www.paruvendu.fr"
    assert settings.city == "Marseille"
    assert settings.postal_code_prefix == "130"
    assert settings.valid_arrondissements == tuple(range(1, 17))
    assert settings.max_ads is None
    assert settings.request_timeout > 0


def test_paruvendu_config_custom_max_ads(tmp_path: Path):
    shared_toml = tmp_path / "config.toml"
    shared_toml.write_text(
        """
[geography]
city = "Marseille"
postal_code_prefix = "130"

[bounds]
valid_arrondissements = [6, 8]
""",
        encoding="utf-8",
    )
    source_toml = tmp_path / "paruvendu.toml"
    source_toml.write_text(
        """
[api]
base_url = "https://www.paruvendu.fr"
search_url_template = "https://www.paruvendu.fr/search/{postcode}?p={page}"
allowed_hosts = ["www.paruvendu.fr"]
listing_path_prefixes = ["/immobilier/location/appartement/"]

[pagination]
pages_per_arrondissement = 2
max_ads = 5

[requests]
request_timeout = 10.0
search_delay = 0.0
detail_delay = 0.0
max_consecutive_failures = 2
raw_text_max_chars = 500
user_agent = "TestAgent/1.0"
accept_language = "fr-FR"
""",
        encoding="utf-8",
    )
    settings = load_paruvendu_config(shared_toml, source_path=source_toml)
    assert settings.arrondissement_postcodes == ("13006", "13008")
    assert settings.max_ads == 5


def test_paruvendu_settings_rejects_invalid_template():
    with pytest.raises(ValueError, match="search_url_template"):
        ParuvenduSettings(
            base_url="https://www.paruvendu.fr",
            search_url_template="https://www.paruvendu.fr/no-placeholders",
            allowed_hosts=("www.paruvendu.fr",),
            listing_path_prefixes=("/immobilier/location/appartement/",),
            pages_per_arrondissement=1,
            max_ads=None,
            request_timeout=10.0,
            search_delay=0.0,
            detail_delay=0.0,
            max_consecutive_failures=2,
            raw_text_max_chars=500,
            user_agent="TestAgent",
            accept_language="fr-FR",
            city="Marseille",
            postal_code_prefix="130",
            valid_arrondissements=(1,),
        )
