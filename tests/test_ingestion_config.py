from pathlib import Path

import pytest

from rentalmarketmarseille.config import (
    PROJECT_ROOT,
    load_config,
    load_ingestion_config,
)


@pytest.fixture
def config_text():
    return (PROJECT_ROOT / "config.toml").read_text(encoding="utf-8")


def test_default_paths_and_data_dir_override(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATA_DIR", raising=False)
    defaults = load_ingestion_config(Path("config.toml"))
    assert defaults.default_mode == "frozen"
    assert defaults.excluded_sources("frozen") == ()
    assert defaults.active_sources("scheduled") == ("bienici", "paruvendu")
    assert defaults.excluded_sources("scheduled") == ("pap",)
    assert defaults.frozen_paths["bienici"] == load_config().bienici_path
    assert defaults.scheduled == {
        "bienici": "live",
        "pap": "excluded",
        "paruvendu": "live",
    }
    assert defaults.live_allowed == {"bienici": True, "pap": False, "paruvendu": True}
    assert not defaults.frozen_acquired_on

    data = tmp_path / "Données test"
    monkeypatch.setenv("DATA_DIR", str(data))
    settings = load_ingestion_config()
    assert settings.raw_dir == data / "raw"
    assert settings.processed_dir == data / "processed"
    assert (
        settings.frozen_paths["pap"] == data / "marseille_scraping_outputs" / "pap.csv"
    )


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        ('manifest_name = "metadata.json"', "", "manifest_name"),
        (
            'manifest_name = "metadata.json"',
            'manifest_name = "../meta.json"',
            "safe relative",
        ),
        ('default_mode = "frozen"', 'default_mode = "invalid"', "default_mode"),
        ('bienici = "live"', 'bienici = "cached"', "Invalid scheduled"),
        ("bienici = true", "bienici = false", "unauthorized"),
        ("bienici = true", 'bienici = "true"', "boolean"),
        ("bienici = true", "unknown = true", "known source"),
        ("pap = false", "", "all three"),
        (
            "[ingestion.frozen_acquired_on]",
            '[ingestion.frozen_acquired_on]\npap = "yesterday"',
            "TOML date",
        ),
        (
            "[ingestion.frozen_acquired_on]",
            "[ingestion.frozen_acquired_on]\npap = 2026-02-31",
            "date",
        ),
        ('raw_subdir = "raw"', 'raw_subdir = "processed/sub"', "separate"),
        ('raw_subdir = "raw"', 'raw_subdir = "marseille_scraping_outputs"', "separate"),
        (
            'raw_subdir = "raw"',
            'raw_subdir = "marseille_cleaning_outputs"',
            "historical",
        ),
        ('raw_subdir = "raw"', 'raw_subdir = "CON"', "safe relative"),
        ('raw_subdir = "raw"', 'raw_subdir = "../raw"', "safe relative"),
    ],
)
def test_invalid_config(tmp_path, config_text, before, after, message):
    path = tmp_path / "config.toml"
    path.write_text(config_text.replace(before, after), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_ingestion_config(path)
