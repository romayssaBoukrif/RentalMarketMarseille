# RentalMarketMarseille

[![Tests](https://github.com/romayssaBoukrif/RentalMarketMarseille/actions/workflows/tests.yml/badge.svg)](https://github.com/romayssaBoukrif/RentalMarketMarseille/actions/workflows/tests.yml)

RentalMarketMarseille combines rental listings from three housing portals into a validated dataset for analyzing rents, property features, and location across Marseille.

## Data Sources

- **Bienici** — `data/marseille_scraping_outputs/bienici.csv`
- **PAP** — `data/marseille_scraping_outputs/pap.csv`
- **ParuVendu** — `data/marseille_scraping_outputs/paruvendu.csv`

Frozen mode reads all three CSVs offline. Scheduled acquisition collects Bienici and ParuVendu live. It excludes PAP because Cloudflare returned HTTP 403 to the automated collector. The historical PAP CSV remains available in frozen mode. [Ingestion guide](docs/ingestion.md)

## Installation

The project requires Python 3.12 or newer and pins 3.12 for uv. With [uv](https://docs.astral.sh/uv/) installed, run these commands from the project root.

```bash
uv python install 3.12
uv sync --locked
```

## Application

Open the dashboard with a published snapshot or a successful local pipeline run.

```bash
uv run streamlit run app/streamlit_app.py
```

**Market Overview** compares rents by surface and furnishing. **Rental Affordability**
compares monthly budgets and upfront costs. **Adjusted Rental Prices** compares
zones for a fixed profile or across surfaces. [KPI definitions](docs/kpis.md)

## Run the Pipeline

```text
ingest → validate → integrate → clean → impute → enrich → validate → save
```

| Mode | Command | Behavior |
|---|---|---|
| Frozen | `uv run python -m rentalmarketmarseille.pipeline --source frozen` | Default. Uses the local CSVs and runs offline. |
| Live | `uv run python -m rentalmarketmarseille.pipeline --source live` | Requests live collection from all three portals. The current configuration rejects this mode because PAP live access is disabled. |
| Scheduled | `uv run python -m rentalmarketmarseille.pipeline --source scheduled` | Uses the two authorized live sources. PAP is excluded by [config.toml](config.toml). |

Each successful run saves `marseille_analysis_ready.parquet` and `metadata.json` in `data/processed/runs/<run_id>/`. The pipeline replaces `data/processed/current.json` only after both files are ready, so a failed run leaves the last validated dataset accessible.

Repeating a frozen run with the same inputs and settings produces equivalent data in a new run directory. GitHub publication skips updates when the data and meaningful source provenance are unchanged. [Pipeline guide](docs/pipeline.md)

## Run the Project

Start Python with `uv run python` and run the following from the project root.

```python
from pathlib import Path

from rentalmarketmarseille.pipeline import run_pipeline

result = run_pipeline(mode="frozen", config_path=Path("config.toml"))
print(result.frame[["source_site", "zipcode", "surface_m2", "price_total_eur"]].head())
print(result.dataset_path)
```

## Run the Tests

```bash
uv run pytest tests/
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
```

## Automation

- [`tests.yml`](.github/workflows/tests.yml) runs Ruff and pytest on pushes and pull requests. [CI & team workflow guide](docs/ci.md)
- [`refresh.yml`](.github/workflows/refresh.yml) installs the locked environment, runs the checks, runs the pipeline, verifies the output, and uploads the Parquet and metadata as the `validated-dataset` artifact.
- In the [Actions tab](https://github.com/romayssaBoukrif/RentalMarketMarseille/actions), open **Refresh validated dataset → Run workflow** and choose `frozen` or `scheduled`. Open the run and its job steps to read logs, and look under **Artifacts** to download the output.
- Refresh runs daily at **05:17 UTC** and can also start manually. Publication runs only on `main` with the manual **publish** input or `PUBLISH_REFRESH_DATASET=true` for scheduled events. [Publication guide](docs/pipeline.md#publish-for-the-dashboard)
- Streamlit prefers the validated Parquet and its `metadata.json` in `data/published/`. Monitoring reads the matching `monitoring.json` beside them. When the published pair is absent, the app follows `data/processed/current.json` and looks for a report in that run alone. The refresh workflow records failed attempts in Actions.

## Output Columns

| Column | Meaning |
|---|---|
| `source_site`, `listing_id`, `url` | Listing portal, source identifier, and listing URL |
| `title`, `raw_text` | Listing title and captured source text |
| `property_type`, `property_type_label` | Standardized property category and display label |
| `surface_m2`, `rooms`, `bedrooms`, `surface_per_room` | Floor area (m²), room and bedroom counts, and area per room (m²) |
| `price_total_eur`, `net_rent_eur`, `price_per_m2` | Monthly rent including charges (€), monthly rent excluding charges (€), and monthly rent per m² (€/m²) |
| `charges_eur`, `charges_share_pct` | Monthly charges (€) and their share of total rent (%) |
| `charges_eur_estimated`, `charges_eur_source` | Estimation flag and provenance of the charges value |
| `depot_garantie_eur`, `honoraires_eur`, `upfront_move_in_cost_eur` | Deposit, agency fees, and total move-in cost (€), including the first month's rent |
| `zipcode`, `arrondissement`, `urban_zone` | Postal code, Marseille district number, and configured urban zone |
| `latitude`, `longitude`, `dist_vieux_port_km` | Coordinates in decimal degrees and distance to Vieux-Port (km) |
| `gps_was_missing`, `has_exact_gps`, `has_valid_gps` | Missing-coordinate flag, coordinate presence flag, and Marseille bounds check |
| `dpe_class`, `ges_class` | Energy performance and greenhouse gas grades (A–G) |
| `dpe_numeric`, `dpe_is_missing` | Numeric energy grade and missing-grade flag |
| `is_furnished`, `has_elevator`, `has_balcony_terrace`, `has_parking` | Furnishing, lift, outdoor space, and parking status |
| `is_furnished_binary`, `has_elevator_binary`, `has_balcony_terrace_binary`, `has_parking_binary` | Numeric versions of those statuses (1 = yes, 0 = no, missing = unknown) |
| `is_renovated` | Renovation indicator derived from trusted listing text |
| `amenities_known_count`, `amenity_score` | Number of known amenity indicators and count of positive indicators |

[Data validation guide](docs/data_validation.md)

## Authors

- Romayssa Boukrif
- Rami Chahine

Master Informatique — Science et Ingénierie des Données, Aix-Marseille Université.
