# Ingestion and snapshots

`ingest()` returns one DataFrame per active source with provenance.
It preserves the source columns and leaves integration, cleaning, validation
and enrichment to later steps.

```python
from rentalmarketmarseille.ingest import ingest

result = ingest(mode="frozen")
for source, frame in result.frames.items():
    print(source, frame.shape, result.metadata[source].fingerprint)
```

| Mode | Policy |
|---|---|
| `frozen` | Default. Read all three configured CSVs locally. |
| `live` | Request all three collectors. Preflight requires explicit authorization for every source. |
| `scheduled` | Apply each portal's `live`, `frozen` or `excluded` policy. Live collection requires explicit authorization in `[ingestion.live_allowed]`. |

The scheduled policy collects Bienici and ParuVendu live and skips PAP entirely
because Cloudflare returned HTTP 403. Only frozen runs use the historical PAP
CSV under this policy. The manifest and pipeline metadata list deliberate
omissions in `excluded_sources`. Each active source must succeed. Maintainers
must verify the source's access conditions before enabling live access.
ParuVendu raises if a search or selected listing request fails, including
failures below its consecutive-failure threshold. A collector or storage
failure raises `IngestionError`, preserves the underlying cause where applicable,
and produces no successful batch or fallback data.

## Layout and reproducibility

The shared `DATA_DIR` override still controls the data root. Historical CSVs
remain in `data/marseille_scraping_outputs/`, and historical cleaned data stays
in its existing directory. Generated output defaults to `data/raw/` for snapshots
and `data/processed/` for future pipeline output. Git ignores both default
directories. Use an ignored location when customizing the generated paths.

A successful batch with live sources publishes `data/raw/<run_id>/metadata.json`
and one CSV per newly collected source. The manifest references frozen sources
in place. Files are staged in a temporary directory on the same filesystem and
published together by rename. Existing runs are protected from overwrites.
Frozen-only runs return metadata in memory and leave storage alone.

The run ID identifies the execution. A snapshot ID identifies a particular
archived dataset or a stable frozen reference. The fingerprint is SHA-256 of
the exact CSV bytes. Live serialization uses UTF-8, LF record endings, quoted
fields, a header, original column and row order, and a collision-free null marker
recorded in the manifest. Equal serialized content has equal fingerprints
across runs. Reordering rows or columns changes the fingerprint. CSV replay
infers non-identifier types. Postal codes and listing identifiers are read as
strings and an archived empty string stays distinct from a missing value.

Each source records its mode, status, row count, original acquisition date when
known, live acquisition interval in UTC, fingerprint, snapshot ID, run ID and
path. Run start and finish are separate UTC timestamps. Use an unquoted ISO
date in `[ingestion.frozen_acquired_on]` when supported by historical evidence.
An omitted date is unknown. To replay a stored source with its provenance,
call `load_frozen(source, csv_path, manifest_path=manifest_path)`. The loader
checks the checksum and row count and retains the original acquisition times
and snapshot identity without publishing another snapshot.

A future pipeline can call `ingest(mode=mode, settings=settings)`, then pass
`result.frames` to integration and log `result.metadata` or the published manifest.

```powershell
uv run --locked --offline pytest tests/test_ingest.py tests/test_ingestion_config.py
```
