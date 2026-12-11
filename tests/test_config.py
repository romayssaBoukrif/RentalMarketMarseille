from pathlib import Path

from rentalmarketmarseille.config import PROJECT_ROOT, load_config


def test_load_default_config(monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)
    cfg = load_config()
    assert cfg.data_dir.resolve() == (PROJECT_ROOT / "data").resolve()
    assert cfg.min_surface_m2 == 9.0
    assert cfg.max_surface_m2 == 350.0
    assert cfg.valid_arrondissements == tuple(range(1, 17))
    assert cfg.city == "Marseille"
    assert cfg.postal_code_prefix == "130"
    assert cfg.numeric_imputation_strategy == "median"


def test_relative_data_dir_resolved_against_config_parent(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)
    custom_toml = tmp_path / "custom_config.toml"
    custom_toml.write_text(
        """
[paths]
data_dir = "relative_data"
scraping_subdir = "raw_scrape"
cleaning_subdir = "clean_out"

[files]
bienici = "b.csv"
pap = "p.csv"
paruvendu = "pv.csv"
merged = "m.csv"
analysis_ready = "ready.csv"

[bounds]
min_surface_m2 = 12.0
valid_arrondissements = [1, 8, 13]
""",
        encoding="utf-8",
    )

    cfg = load_config(custom_toml)
    assert cfg.data_dir == tmp_path / "relative_data"
    assert cfg.scraping_dir == tmp_path / "relative_data" / "raw_scrape"
    assert cfg.bienici_path == tmp_path / "relative_data" / "raw_scrape" / "b.csv"
    assert cfg.analysis_ready_path == tmp_path / "relative_data" / "clean_out" / "ready.csv"
    assert cfg.min_surface_m2 == 12.0
    assert cfg.valid_arrondissements == (1, 8, 13)


def test_data_dir_env_var_overrides_toml(tmp_path: Path, monkeypatch):
    override_dir = tmp_path / "env_override_data"
    monkeypatch.setenv("DATA_DIR", str(override_dir))

    cfg = load_config()
    assert cfg.data_dir == override_dir
    assert cfg.scraping_dir == override_dir / "marseille_scraping_outputs"
    assert cfg.cleaning_dir == override_dir / "marseille_cleaning_outputs"
    assert cfg.merged_path == override_dir / "marseille_cleaning_outputs" / "marseille_merged.csv"
