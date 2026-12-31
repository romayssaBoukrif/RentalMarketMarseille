# Data pipeline and scheduled refresh

The pipeline runs ingestion → raw Pandera validation → integration → cleaning →
charge imputation → feature engineering → final Pandera validation → publication.
Each step uses the existing production module. Integration uses the validated source
frames, and publication uses the final validator's output.

```powershell
uv sync --locked
uv run python -m rentalmarketmarseille.pipeline --source frozen
uv run python -m rentalmarketmarseille.pipeline --help
uv run pytest tests/test_pipeline.py -v
```

- `--source frozen` is the default and uses the reference CSVs.
- `--source scheduled` follows the per-source settings in `config.toml`.
  Bienici and ParuVendu use authorized live collection. Cloudflare denied PAP
  automation with HTTP 403. Scheduled runs skip the collector and historical CSV.
- `--source live` requests live acquisition for every source and fails unless
  every source is authorized. The current policy denies live PAP acquisition.

`--config PATH` accepts an absolute or repository-relative TOML path. Every
stage uses that configuration and honors `DATA_DIR`.

```python
from rentalmarketmarseille.pipeline import run_pipeline

result = run_pipeline(mode="frozen")  # Optional config_path=...
print(result.frame.shape, result.dataset_path, result.row_counts)
```

`PipelineResult` also provides `metadata_path`, `current_path`, `run_id`,
`mode`, `source_metadata`, the cross-source `duplicate_candidates` DataFrame,
and UTC start and finish timestamps. Candidate rows are retained for diagnosis.

For PAP live runs, install Chromium with `uv run playwright install chromium`.
`uv sync` installs the Playwright Python package. The environment cell in
`src/rentalmarketmarseille/test.ipynb` checks the same interpreter and launches
Chromium on a blank page. Live cells are manually enabled one at a time.

## Find the current dataset

The processed directory defaults to `data/processed`. `[pipeline]` configures
`output_filename` (Parquet) and `metadata_filename` (JSON). Both are plain
filenames within a versioned directory.

```text
data/processed/
├── current.json
└── runs/<run_id>/
    ├── marseille_analysis_ready.parquet
    └── metadata.json
```

```python
import json
import pandas as pd
from rentalmarketmarseille.config import load_ingestion_config

processed = load_ingestion_config().processed_dir
current = json.loads((processed / "current.json").read_text(encoding="utf-8"))
frame = pd.read_parquet(processed / current["dataset_path"])
metadata = json.loads((processed / current["metadata_path"]).read_text(encoding="utf-8"))
```

Read the pointer once and use both paths from that read. The pipeline stages
and verifies the Parquet and JSON on the same filesystem, installs the
complete version directory, and atomically replaces `current.json`. A failure
before the pointer update keeps the prior publication current. A failed
pointer replacement removes the attempted version. Earlier successful versions
remain readable. The Parquet omits the pandas index and preserves data values,
column order, and types.

The metadata records the processed run and ingestion run IDs and timestamps,
the publication time, Parquet byte fingerprint, row counts, charge estimation
counts, candidate duplicate count, and source provenance including any raw
manifest. Frozen historical dates remain unknown when the source has no date.
A failed stage raises a chained `PipelineError` and the CLI exits nonzero.
An archived raw acquisition can remain after a processed failure.

Identical frozen inputs, configuration, and locked dependencies produce
logically equivalent datasets. Each successful execution creates an independent
publication with its own metadata. The archive fingerprint describes the
Parquet bytes, and logical equivalence is checked at the DataFrame level.

## Run a refresh on GitHub Actions

`tests.yml` runs lint, format checks, and offline tests on pushes and pull
requests. `refresh.yml` repeats those checks in the locked environment before
calling `pipeline.run_pipeline()` through `rentalmarketmarseille.refresh`. The
refresh job uses the production pipeline for ingestion through publication and
requires no Chromium installation.

1. Make the workflow available on the repository's default branch. The intended
   default branch is `main`. Verify it in the repository settings.
2. Open **Actions → Refresh validated dataset → Run workflow**, select
   `main`, choose `frozen`, and leave **publish** off.
3. Open the successful run and download **validated-dataset** under **Artifacts**.
   The ZIP contains the Parquet file and its metadata. [GitHub artifact download guide](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/download-workflow-artifacts).
4. The scheduled trigger runs daily at 05:17 UTC on the default branch.
   The monitoring artifact contains the quality checks and portal drift results.
   [GitHub schedule and dispatch documentation](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows).

The export verifies that both paths in `current.json` belong to the exact run
that just finished. It checks the Parquet fingerprint and row count. The artifact
metadata points to the Parquet filename alongside it and carries source modes,
acquisition dates when known, row counts, source fingerprints and snapshot IDs,
the pipeline run ID, and the successful refresh timestamp. A frozen PAP snapshot
keeps its historical acquisition date or records it as unknown.

## Publish for the dashboard

Streamlit reads `marseille_analysis_ready.parquet`, `metadata.json` and
`monitoring.json` together under `data/published/`. It verifies the dataset
fingerprint and matches the report to the run and its timestamps. Missing or
inconsistent diagnostics are marked unavailable. With no published dataset
pair, Streamlit follows the local processed pointer and reads only that run's
report. The date describes the active dataset. Check Actions for the latest attempt.

Monitoring checks the required active portals at their configured thresholds.
Scheduled exclusions appear separately in metadata. Drift compares each active
portal with its own reference rows. Without matching samples the report shows
insufficient history. A drift warning is advisory. Blocking checks stop publication.

Manual publication requires the
**publish** checkbox. Scheduled publication requires the repository Actions
variable `PUBLISH_REFRESH_DATASET` to be set explicitly to `true`. With
publication disabled, the workflow still uploads an artifact.

The publication job verifies the run IDs, fingerprints and report before
installing all three files together.
It skips the commit when the DataFrame, stage counts, duplicate candidate count,
acquisition policy, and per-source mode, acquisition date, row count and fingerprint match the last
publication. Run IDs, refresh timestamps, and differences in Parquet encoding
alone do not trigger a commit. The artifact from each run still contains that
run's metadata.

If a stage fails, later steps stop and the previous dashboard dataset stays in
place. Acquisitions honor each collector's pagination rules and fail on access
restrictions or incomplete data without falling back to frozen inputs. The push
uses the tested revision as its base and fails if a concurrent update to
`main` prevents a fast-forward.
