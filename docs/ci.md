# Continuous Integration & Team Workflow (`#17` and `#19`)

## CI Workflow (`.github/workflows/tests.yml`)

The `tests` workflow runs on every `push` to any branch and on every `pull_request` targeting `main`:

- **Runner & actions**: `ubuntu-latest`, `actions/checkout@v7`, `astral-sh/setup-uv@v10.4.2` (Python 3.12 pinned via `.python-version`).
- **Locked environment**: `uv sync --locked` installs exact versions from `uv.lock`.
- **Quality & test gates**:
  1. `uv run ruff check src/ tests/`
  2. `uv run ruff format --check src/ tests/`
  3. `uv run pytest` (365 offline unit and integration tests using frozen fixtures; zero network calls, secrets, or local path assumptions).
- **Separation from scheduled refresh**: `.github/workflows/refresh.yml` runs on manual `workflow_dispatch` (and scheduled cron once enabled) to prepare/publish `data/published/`, keeping PR CI fast and isolated from live scraping.
- **Status badge**: Displayed under the repository title in [README.md](../README.md).

## Red-then-Green PR Safety Loop (`#19`)

To verify that CI blocks broken changes before merge:

1. **Red check (`ci/continuous-integration`, commit `6e8b119`)**: Pushed a deliberate failing assertion in `tests/test_kpis.py`. GitHub Actions workflow `tests` failed automatically within ~13 seconds (`FAILED tests/test_kpis.py::test_ci_red_green_safety_check`), preventing merge.
   - Red run URL: `https://github.com/romayssaBoukrif/RentalMarketMarseille/actions/workflows/tests.yml?query=branch%3Aci%2Fcontinuous-integration`
2. **Green check (`ci/continuous-integration`, follow-up fix commit)**: Replaced the deliberate failure with `test_empty_dataframe_and_negative_budget_edge_cases` and added this CI documentation. Ruff lint, Ruff format, and all 365 `pytest` tests passed before peer review and merge into `main`.
   - Green `main` workflow URL: `https://github.com/romayssaBoukrif/RentalMarketMarseille/actions/workflows/tests.yml?query=branch%3Amain`

## Checkpoint Status & Merged Pull Requests

- **Intermediate 9 Dec 2026 checkpoint**: Completed after the 9 Dec intermediate date as modular pipeline stages, validation gates, KPI extraction, and CI were finalized and integrated into `main` on 12–13 Dec 2026 ahead of the 3 Jan 2027 final hand-in.
- **Peer-reviewed feature PRs merged into `main`**:
  - `#34` (`feat/data-cleaning`): Listing deduplication, bounds filtering, and amenity normalization
  - `#35` (`feat/data-enrichment`): Missing-charge imputation (`imputation.py`) and feature engineering (`features.py`)
  - `#38` (`feat/data-validation`): Raw source and analysis-ready Pandera validation contracts (`raw_validation.py`, `validation.py`)
  - `#39` (`feat/kpi-functions`): Reusable rental-market KPI functions and ANCOVA model (`kpis.py`)
  - `#40` (`feat/data-pipeline`): End-to-end orchestration (`pipeline.py`), safe publication (`refresh.py`), and scheduled workflow (`refresh.yml`)
