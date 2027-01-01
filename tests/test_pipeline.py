import importlib
import json
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from test_raw_validation import _bienici_row, _pap_row, _paruvendu_row

from rentalmarketmarseille import pipeline, refresh
from rentalmarketmarseille.config import DEFAULT_CONFIG_PATH, load_ingestion_config
from rentalmarketmarseille.ingest import load_frozen
from rentalmarketmarseille.snapshots import fingerprint
from rentalmarketmarseille.sources.paruvendu import ParuvenduCollectionError

STAGES = (
    "ingest",
    "validate_raw_batch",
    "integrate_sources",
    "clean_listings",
    "impute_missing_charges",
    "build_enrichment_features",
    "validate_analysis_ready",
    "_publish",
)


@pytest.fixture(autouse=True)
def forbid_collection(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("Unexpected network or browser use")

    monkeypatch.setattr("requests.sessions.Session.request", blocked)
    monkeypatch.setattr("rentalmarketmarseille.sources.pap.sync_playwright", blocked)


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "Données test"))
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "Réglages pipeline.toml"
    text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    for source in ("bienici", "paruvendu"):
        text = text.replace(f'{source} = "live"', f'{source} = "frozen"')
        text = text.replace(f"{source} = true", f"{source} = false")
    text = text.replace('pap = "excluded"', 'pap = "frozen"')
    text = text.replace("min_train_rows = 10", "min_train_rows = 2")
    text = text.replace("cv_splits = 5", "cv_splits = 2")
    text = text.replace("marseille_analysis_ready.parquet", "résultat test.parquet")
    text = text.replace(
        'metadata_filename = "metadata.json"', 'metadata_filename = "rapport.json"'
    )
    text = text.replace(
        "[ingestion.frozen_acquired_on]",
        "[ingestion.frozen_acquired_on]\nbienici = 2025-05-01",
    )
    path.write_text(text, encoding="utf-8")
    settings = load_ingestion_config(path)
    samples = {
        "bienici": _bienici_row(id="000123"),
        "pap": _pap_row(),
        "paruvendu": _paruvendu_row(charges_eur=None),
    }
    for source, file in settings.frozen_paths.items():
        file.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([samples[source]]).to_csv(file, index=False)
    return path, settings


def test_real_frozen_round_trip_and_idempotence(frozen):
    path, settings = frozen
    before = {name: file.read_bytes() for name, file in settings.frozen_paths.items()}
    first = pipeline.run_pipeline(config_path=path)
    second = pipeline.run_pipeline("scheduled", config_path=path)
    pd.testing.assert_frame_equal(first.frame, second.frame)
    assert (
        first.row_counts
        == second.row_counts
        == dict.fromkeys(
            [
                "raw",
                "raw_validated",
                "integrated",
                "cleaned",
                "imputed",
                "enriched",
                "final",
            ],
            3,
        )
    )
    assert first.run_id != second.run_id
    assert first.dataset_path.name == "résultat test.parquet"
    assert first.metadata_path.name == "rapport.json"
    assert first.dataset_path.is_relative_to(settings.processed_dir)
    read = pd.read_parquet(second.dataset_path)
    # The Parquet file intentionally omits the pandas index.
    pd.testing.assert_frame_equal(read, second.frame.reset_index(drop=True))
    assert "000123" in read["listing_id"].values
    assert set(read["zipcode"]) == {"13001", "13006", "13008"}
    assert pd.api.types.is_bool_dtype(read["charges_eur_estimated"])
    assert pd.api.types.is_numeric_dtype(read["price_total_eur"])
    assert read["latitude"].isna().any()
    pointer = json.loads(second.current_path.read_text(encoding="utf-8"))
    manifest = json.loads(second.metadata_path.read_text(encoding="utf-8"))
    assert pointer["run_id"] == manifest["run_id"] == second.run_id
    assert settings.processed_dir / pointer["dataset_path"] == second.dataset_path
    assert settings.processed_dir / pointer["metadata_path"] == second.metadata_path
    assert manifest["dataset_fingerprint"] == fingerprint(
        second.dataset_path.read_bytes()
    )
    assert manifest["row_counts"] == second.row_counts
    assert (
        manifest["estimated_charges"] == int(read["charges_eur_estimated"].sum()) == 1
    )
    assert manifest["cross_source_duplicate_candidates"] == len(
        second.duplicate_candidates
    )
    assert manifest["mode"] == "scheduled"
    assert manifest["sources"]["bienici"]["acquired_on"] == "2025-05-01"
    assert manifest["sources"]["pap"]["acquired_on"] is None
    assert manifest["ingestion"]["manifest_path"] is None
    assert manifest["started_at"] <= manifest["ingestion"]["started_at"]
    assert manifest["finished_at"] == manifest["published_at"]
    for source, file in settings.frozen_paths.items():
        assert manifest["sources"][source]["mode"] == "frozen"
        assert manifest["sources"][source]["acquisition_started_at"] is None
        assert (
            first.source_metadata[source].fingerprint
            == second.source_metadata[source].fingerprint
        )
        assert file.read_bytes() == before[source]


def test_scheduled_two_source_pipeline_and_failed_refresh(
    frozen, monkeypatch, tmp_path
):
    path, settings = frozen
    before = pipeline.run_pipeline("frozen", config_path=path)
    assert set(before.source_metadata) == set(settings.frozen_paths)
    previous = tmp_path / "previous"
    published = tmp_path / "published"
    refresh.export_current(path, before.run_id, previous)
    _write_report(previous)
    assert refresh.publish_artifact(previous, published, path)
    assert (published / "raw" / "pap.csv").is_file()
    text = path.read_text(encoding="utf-8").replace(
        'pap = "frozen"', 'pap = "excluded"'
    )
    for site in ("bienici", "paruvendu"):
        text = text.replace(f'{site} = "frozen"', f'{site} = "live"')
        text = text.replace(f"{site} = false", f"{site} = true")
        monkeypatch.setattr(f"rentalmarketmarseille.ingest.load_{site}_config", Mock())
        frame, _ = load_frozen(site, settings.frozen_paths[site])
        monkeypatch.setattr(
            f"rentalmarketmarseille.ingest.fetch_{site}", Mock(return_value=frame)
        )
    path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(
        "rentalmarketmarseille.ingest.load_frozen", Mock(side_effect=AssertionError)
    )
    monkeypatch.setattr(
        "rentalmarketmarseille.ingest.fetch_pap", Mock(side_effect=AssertionError)
    )
    result = pipeline.run_pipeline("scheduled", config_path=path)
    assert set(result.frame["source_site"]) == {"bienici", "paruvendu"}
    assert result.row_counts["raw_validated"] == result.row_counts["final"] == 2
    artifact = tmp_path / "verified"
    refresh.export_current(path, result.run_id, artifact)
    metadata = json.loads((artifact / refresh.METADATA).read_bytes())
    assert metadata["excluded_sources"] == ["pap"]
    assert set(metadata["sources"]) == {"bienici", "paruvendu"}
    raw = artifact / "raw"
    assert {p.name for p in raw.iterdir()} == {
        "bienici.csv",
        "paruvendu.csv",
        refresh.METADATA,
    }
    for site, info in result.source_metadata.items():
        assert (raw / f"{site}.csv").read_bytes() == info.snapshot_path.read_bytes()
    assert json.loads((raw / refresh.METADATA).read_bytes())["excluded_sources"] == [
        "pap"
    ]
    _write_report(artifact)
    assert refresh.publish_artifact(artifact, published, path)
    assert _publication_files(raw) == _publication_files(published / "raw")
    assert not (published / "raw" / "pap.csv").exists()
    initial = _publication_files(published)
    (raw / "pap.csv").write_bytes((previous / "raw" / "pap.csv").read_bytes())
    with pytest.raises(ValueError, match="unexpected"):
        refresh.publish_artifact(artifact, published, path)
    assert _publication_files(published) == initial
    pointer = result.current_path.read_bytes()
    for site in ("bienici", "paruvendu"):
        monkeypatch.setattr(
            f"rentalmarketmarseille.ingest.fetch_{site}",
            Mock(side_effect=RuntimeError("unavailable")),
        )
        with pytest.raises(pipeline.PipelineError, match=site):
            pipeline.run_pipeline("scheduled", config_path=path)
        assert result.current_path.read_bytes() == pointer
        monkeypatch.setattr(
            f"rentalmarketmarseille.ingest.fetch_{site}",
            Mock(return_value=load_frozen(site, settings.frozen_paths[site])[0]),
        )


def test_cli_binds_report_to_verified_dataset(frozen, tmp_path):
    from rentalmarketmarseille.monitoring_cli import run_cli

    config_path, _ = frozen
    result = pipeline.run_pipeline(config_path=config_path)
    artifact = tmp_path / "artifact"
    refresh.export_current(config_path, result.run_id, artifact)
    # This three-row fixture is below the configured publication thresholds.
    assert run_cli(artifact, artifact, config_path=config_path) == 1
    report = json.loads((artifact / refresh.REPORT_JSON).read_bytes())
    assert report["dataset_fingerprint"] == fingerprint(
        (artifact / refresh.DATASET).read_bytes()
    )
    assert report["run_id"] == result.run_id
    with pytest.raises(ValueError, match="authorize"):
        refresh.publish_artifact(artifact, tmp_path / "published", config_path)
    assert not (tmp_path / "published").exists()
    (artifact / refresh.DATASET).write_bytes(b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        run_cli(artifact, artifact, config_path=config_path)


def _publication_files(folder):
    return {
        file.relative_to(folder).as_posix(): file.read_bytes()
        for file in folder.rglob("*")
        if file.is_file()
    }


def _write_report(artifact):
    metadata = json.loads((artifact / refresh.METADATA).read_bytes())
    stamp = datetime.now(UTC).isoformat()
    report = {
        "run_id": metadata["run_id"],
        "dataset_fingerprint": metadata["dataset_fingerprint"],
        "status": "ok",
        "blocking": False,
        "monitoring": {
            "run_id": metadata["run_id"],
            "checked_at": stamp,
            "status": "ok",
            "checks": [{"name": "completeness:final_rows", "severity": "ok"}],
            "blocking_count": 0,
            "warning_count": 0,
        },
        "drift": {
            "generated_at": stamp,
            "status": "insufficient_history",
            "results": [],
        },
    }
    (artifact / refresh.REPORT_JSON).write_text(json.dumps(report), encoding="utf-8")
    return report


def test_refresh_publishes_new_drift_history_for_unchanged_data(frozen, tmp_path):
    config_path, _ = frozen
    published = tmp_path / "published"
    first = pipeline.run_pipeline(config_path=config_path)
    artifact = tmp_path / "first"
    refresh.export_current(config_path, first.run_id, artifact)
    _write_report(artifact)
    assert refresh.publish_artifact(artifact, published, config_path)

    second = pipeline.run_pipeline(config_path=config_path)
    artifact = tmp_path / "second"
    refresh.export_current(config_path, second.run_id, artifact)
    report = _write_report(artifact)
    report["drift"].update(
        status="ok",
        warning_count=0,
        results=[
            {
                "source": "bienici",
                "column": "surface_m2",
                "method": "wasserstein",
                "status": "ok",
                "drift_score": 0.0,
                "threshold": 0.1,
                "reference_date": "2025-05-01",
                "current_date": "2025-05-01",
                "reference_size": 42,
                "current_size": 42,
            }
        ],
    )
    path = artifact / refresh.REPORT_JSON
    path.write_text(json.dumps(report), encoding="utf-8")
    assert refresh.publish_artifact(artifact, published, config_path)
    public = json.loads((published / refresh.METADATA).read_bytes())
    diagnostics = json.loads((published / refresh.REPORT_JSON).read_bytes())
    assert diagnostics["drift"]["status"] == "ok"
    assert public["run_id"] == diagnostics["run_id"] == second.run_id
    assert diagnostics["monitoring"]["run_id"] == second.run_id
    assert diagnostics["dataset_fingerprint"] == public["dataset_fingerprint"]
    assert public["dataset_fingerprint"] == fingerprint(
        (published / refresh.DATASET).read_bytes()
    )

    report["drift"].update(html_path="temp/drift.html", json_path="temp/drift.json")
    path.write_text(json.dumps(report), encoding="utf-8")
    assert not refresh.publish_artifact(artifact, published, config_path)
    for field, value in (
        ("drift_score", 0.05),
        ("threshold", 0.2),
        ("reference_date", "2025-04-30"),
        ("reference_size", 44),
        ("current_size", 43),
    ):
        report["drift"]["results"][0][field] = value
        path.write_text(json.dumps(report), encoding="utf-8")
        assert refresh.publish_artifact(artifact, published, config_path), field

    report["monitoring"]["checks"][0].update(value=3, threshold=2)
    path.write_text(json.dumps(report), encoding="utf-8")
    assert refresh.publish_artifact(artifact, published, config_path)
    report["status"] = "warning"
    report["monitoring"].update(status="warning", warning_count=1)
    report["monitoring"]["checks"][0]["severity"] = "warning"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert refresh.publish_artifact(artifact, published, config_path)
    assert not refresh.publish_artifact(artifact, published, config_path)


def test_frozen_archive_is_byte_exact_and_upgrades_legacy_publications(
    frozen, tmp_path
):
    config_path, settings = frozen
    artifact, published = tmp_path / "artifact", tmp_path / "published"
    result = pipeline.run_pipeline(config_path=config_path)
    refresh.export_current(config_path, result.run_id, artifact)
    _write_report(artifact)
    assert refresh.publish_artifact(artifact, published, config_path)
    metadata = json.loads((published / refresh.METADATA).read_bytes())
    raw = published / "raw"
    manifest = json.loads((raw / refresh.METADATA).read_bytes())
    assert manifest["run_id"] == result.run_id
    assert manifest["dataset_fingerprint"] == fingerprint(
        (published / refresh.DATASET).read_bytes()
    )
    assert manifest["ingestion_run_id"] == metadata["ingestion"]["run_id"]
    assert manifest["excluded_sources"] == []
    assert manifest["sources"] == metadata["sources"]
    assert all("snapshot_path" not in source for source in manifest["sources"].values())
    for site, file in settings.frozen_paths.items():
        snapshot = raw / f"{site}.csv"
        assert snapshot.read_bytes() == file.read_bytes()
        info = manifest["sources"][site]
        assert info["fingerprint"] == fingerprint(snapshot.read_bytes())
        assert info["row_count"] == 1
        _, replay = load_frozen(site, snapshot, manifest_path=raw / refresh.METADATA)
        assert replay.snapshot_id == info["snapshot_id"]
    assert not refresh.publish_artifact(artifact, published, config_path)
    raw.rename(tmp_path / "archived")
    assert refresh.publish_artifact(artifact, published, config_path)
    assert _publication_files(raw) == _publication_files(artifact / "raw")
    assert not refresh.publish_artifact(artifact, published, config_path)


@pytest.mark.parametrize(
    "problem", ["missing", "corrupt", "rows", "other_run", "unexpected"]
)
def test_invalid_raw_snapshot_preserves_publication(frozen, tmp_path, problem):
    config_path, _ = frozen
    artifact, published = tmp_path / "artifact", tmp_path / "published"
    result = pipeline.run_pipeline(config_path=config_path)
    refresh.export_current(config_path, result.run_id, artifact)
    _write_report(artifact)
    refresh.publish_artifact(artifact, published, config_path)
    before = _publication_files(published)
    raw = artifact / "raw"
    file = raw / "pap.csv"
    if problem == "missing":
        file.unlink()
    elif problem == "corrupt":
        file.write_bytes(file.read_bytes() + b"\n")
    elif problem == "unexpected":
        (raw / "config.live.local.toml").write_text("unexpected", encoding="utf-8")
    else:
        manifest = json.loads((raw / refresh.METADATA).read_bytes())
        if problem == "other_run":
            manifest["run_id"] = "0" * 32
        else:
            manifest["sources"]["pap"]["row_count"] += 1
            metadata = json.loads((artifact / refresh.METADATA).read_bytes())
            metadata["sources"] = manifest["sources"]
            (artifact / refresh.METADATA).write_text(
                json.dumps(metadata), encoding="utf-8"
            )
        (raw / refresh.METADATA).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        refresh.publish_artifact(artifact, published, config_path)
    assert before == _publication_files(published)


def test_raw_bytes_can_change_without_changing_final_rows(frozen, tmp_path):
    path, settings = frozen
    published = tmp_path / "published"
    first = pipeline.run_pipeline(config_path=path)
    artifact = tmp_path / "first"
    refresh.export_current(path, first.run_id, artifact)
    _write_report(artifact)
    refresh.publish_artifact(artifact, published, path)
    file = settings.frozen_paths["pap"]
    file.write_bytes(b"\xef\xbb\xbf" + file.read_bytes())
    with pytest.raises(ValueError, match="fingerprint"):
        refresh.export_current(path, first.run_id, tmp_path / "obsolete")
    second = pipeline.run_pipeline(config_path=path)
    pd.testing.assert_frame_equal(first.frame, second.frame)
    artifact = tmp_path / "second"
    refresh.export_current(path, second.run_id, artifact)
    _write_report(artifact)
    assert refresh.publish_artifact(artifact, published, path)
    assert (published / "raw" / "pap.csv").read_bytes() == file.read_bytes()


@pytest.mark.parametrize(
    "sensitive", ["contact@example.org", "06 11 22 33 44", "api_key=example"]
)
def test_sensitive_csv_is_not_exported(frozen, tmp_path, sensitive):
    config_path, settings = frozen
    file = settings.frozen_paths["pap"]
    frame = pd.read_csv(file)
    frame["raw_text"] = sensitive
    frame.to_csv(file, index=False)
    result = pipeline.run_pipeline(config_path=config_path)
    artifact = tmp_path / "artifact"
    with pytest.raises(ValueError, match="credentials"):
        refresh.export_current(config_path, result.run_id, artifact)
    assert not artifact.exists()


def test_refresh_exports_current_run_and_skips_equivalent_publication(frozen, tmp_path):
    config_path, _ = frozen
    artifact = tmp_path / "Refresh artifact"
    published = tmp_path / "data" / "published"
    first = pipeline.run_pipeline(config_path=config_path)
    refresh.export_current(config_path, first.run_id, artifact)
    _write_report(artifact)
    assert refresh.publish_artifact(artifact, published, config_path)
    dataset, metadata = published / refresh.DATASET, published / refresh.METADATA
    before = dataset.read_bytes(), metadata.read_bytes()
    public = json.loads(before[1])
    assert public["dataset_path"] == refresh.DATASET
    assert public["dataset_fingerprint"] == fingerprint(before[0])
    assert public["run_id"] == first.run_id and public["published_at"]
    assert "manifest_path" not in public["ingestion"]
    assert all("snapshot_path" not in entry for entry in public["sources"].values())
    assert public["sources"]["pap"]["mode"] == "frozen"
    assert public["sources"]["pap"]["acquired_on"] is None
    assert public["sources"]["pap"]["row_count"] == 1
    assert public["sources"]["pap"]["fingerprint"]
    assert public["sources"]["bienici"]["acquired_on"] == "2025-05-01"

    second = pipeline.run_pipeline(config_path=config_path)
    artifact = tmp_path / "Second refresh artifact"
    refresh.export_current(config_path, second.run_id, artifact)
    artifact_dataset = artifact / refresh.DATASET
    artifact_metadata = artifact / refresh.METADATA
    # A different Parquet layout can represent the same DataFrame.
    second.frame.to_parquet(artifact_dataset, compression="gzip", index=False)
    updated = json.loads(artifact_metadata.read_bytes())
    updated["dataset_fingerprint"] = fingerprint(artifact_dataset.read_bytes())
    raw_metadata = artifact / "raw" / refresh.METADATA
    raw_manifest = json.loads(raw_metadata.read_bytes())
    raw_manifest["dataset_fingerprint"] = updated["dataset_fingerprint"]
    raw_metadata.write_text(json.dumps(raw_manifest), encoding="utf-8")
    artifact_metadata.write_text(json.dumps(updated), encoding="utf-8")
    assert updated["dataset_fingerprint"] != public["dataset_fingerprint"]
    _write_report(artifact)
    assert not refresh.publish_artifact(artifact, published, config_path)
    assert (
        json.loads((published / refresh.REPORT_JSON).read_bytes())["run_id"]
        == first.run_id
    )
    assert (dataset.read_bytes(), metadata.read_bytes()) == before

    updated["sources"]["pap"]["acquired_on"] = "2025-06-01"
    artifact_metadata.write_text(json.dumps(updated), encoding="utf-8")
    raw_manifest["sources"] = updated["sources"]
    raw_metadata.write_text(json.dumps(raw_manifest), encoding="utf-8")
    _write_report(artifact)
    assert refresh.publish_artifact(artifact, published, config_path)
    assert json.loads(metadata.read_bytes())["run_id"] == second.run_id


@pytest.mark.parametrize("failure", ["stale", "path", "run_id", "missing", "corrupt"])
def test_refresh_rejects_invalid_current_output(frozen, tmp_path, failure):
    config_path, _ = frozen
    result = pipeline.run_pipeline(config_path=config_path)
    artifact = tmp_path / "artifact"
    refresh.export_current(config_path, result.run_id, artifact)
    output = artifact / refresh.DATASET
    before = output.read_bytes()
    run_id = result.run_id
    if failure == "stale":
        run_id = "0" * 32
    elif failure == "path":
        current = json.loads(result.current_path.read_bytes())
        current["dataset_path"] = "../outside.parquet"
        result.current_path.write_text(json.dumps(current), encoding="utf-8")
    elif failure == "run_id":
        metadata = json.loads(result.metadata_path.read_bytes())
        metadata["run_id"] = "0" * 32
        result.metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    elif failure == "missing":
        result.dataset_path.unlink()
    else:
        result.dataset_path.write_bytes(b"invalid")

    with pytest.raises((ValueError, FileNotFoundError)):
        refresh.export_current(config_path, run_id, artifact)
    assert output.read_bytes() == before


@pytest.mark.parametrize(
    "problem", ["missing", "mismatch", "blocking", "fingerprint", "nested", "check"]
)
def test_invalid_report_preserves_last_publication(frozen, tmp_path, problem):
    config_path, _ = frozen
    result = pipeline.run_pipeline(config_path=config_path)
    artifact, published = tmp_path / "artifact", tmp_path / "published"
    refresh.export_current(config_path, result.run_id, artifact)
    report = _write_report(artifact)
    refresh.publish_artifact(artifact, published, config_path)
    before = _publication_files(published)
    assert set(before) == {
        refresh.DATASET,
        refresh.METADATA,
        refresh.REPORT_JSON,
        "raw/metadata.json",
        "raw/bienici.csv",
        "raw/pap.csv",
        "raw/paruvendu.csv",
    }
    path = artifact / refresh.REPORT_JSON
    if problem == "missing":
        path.unlink()
    else:
        if problem == "mismatch":
            report["run_id"] = "other"
        elif problem == "blocking":
            report["blocking"] = True
        elif problem == "nested":
            report["monitoring"]["run_id"] = "other"
        elif problem == "check":
            report["monitoring"]["checks"][0]["severity"] = "blocking"
        else:
            report["dataset_fingerprint"] = "0" * 64
        path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError):
        refresh.publish_artifact(artifact, published, config_path)
    assert _publication_files(published) == before


def test_refresh_preserves_previous_publication_when_install_fails(
    frozen, tmp_path, monkeypatch
):
    config_path, _ = frozen
    result = pipeline.run_pipeline(config_path=config_path)
    artifact, published = tmp_path / "artifact", tmp_path / "published"
    refresh.export_current(config_path, result.run_id, artifact)
    _write_report(artifact)
    refresh.publish_artifact(artifact, published, config_path)
    before = _publication_files(published)

    artifact_metadata = artifact / refresh.METADATA
    metadata = json.loads(artifact_metadata.read_bytes())
    metadata["sources"]["pap"]["acquired_on"] = "2025-06-01"
    artifact_metadata.write_text(json.dumps(metadata), encoding="utf-8")
    raw_metadata = artifact / "raw" / refresh.METADATA
    raw_manifest = json.loads(raw_metadata.read_bytes())
    raw_manifest["sources"] = metadata["sources"]
    raw_metadata.write_text(json.dumps(raw_manifest), encoding="utf-8")
    install = refresh._publish_directory

    def reject_staged_install(stage, destination):
        if stage.name == "dataset":
            raise OSError("install failed")
        install(stage, destination)

    monkeypatch.setattr(refresh, "_publish_directory", reject_staged_install)
    with pytest.raises(OSError, match="install failed"):
        refresh.publish_artifact(artifact, published, config_path)
    assert _publication_files(published) == before


def test_orchestration_uses_validated_frames_and_one_config(frozen, monkeypatch):
    path, _ = frozen
    calls = Mock()
    loaders = (
        "load_config",
        "load_ingestion_config",
        "load_integration_config",
        "load_enrichment_config",
    )
    spies = {}
    for name in (*loaders, *STAGES):
        original = getattr(pipeline, name)
        output = []

        def capture(*args, original=original, output=output, **kwargs):
            output.append(original(*args, **kwargs))
            return output[-1]

        spy = Mock(side_effect=capture)
        calls.attach_mock(spy, name)
        monkeypatch.setattr(pipeline, name, spy)
        spies[name] = (spy, output)
    result = pipeline.run_pipeline(config_path=path)
    assert [call[0] for call in calls.mock_calls] == [*loaders, *STAGES]
    for name in loaders:
        spies[name][0].assert_called_once_with(path)
    acquired = spies["ingest"][1][0]
    raw_call = spies["validate_raw_batch"][0].call_args
    assert raw_call.args[0] is acquired.frames
    assert raw_call.kwargs["metadata"] is acquired.metadata
    validated = spies["validate_raw_batch"][1][0]
    inputs = spies["integrate_sources"][0].call_args.args
    assert all(
        value is validated[source]
        for value, source in zip(inputs[:3], validated, strict=True)
    )
    chain = STAGES[2:]
    for previous, following in pairwise(chain):
        output = spies[previous][1][0]
        assert spies[following][0].call_args.args[0] is (
            output[0] if previous == "clean_listings" else output
        )
    assert result.frame is spies["validate_analysis_ready"][1][0]
    assert result.duplicate_candidates is spies["clean_listings"][1][0][1]


@pytest.mark.parametrize(
    ("name", "stage"),
    list(
        zip(
            STAGES[:-1],
            (
                "ingestion",
                "raw validation",
                "integration",
                "cleaning",
                "imputation",
                "feature engineering",
                "final validation",
            ),
            strict=True,
        )
    ),
)
def test_failed_stage_stops_execution(frozen, monkeypatch, name, stage):
    path, settings = frozen
    failure = RuntimeError("stage failure")
    failure_index = STAGES.index(name)
    monkeypatch.setattr(pipeline, name, Mock(side_effect=failure))
    later = [Mock() for _ in STAGES[failure_index + 1 :]]
    for function, mock in zip(STAGES[failure_index + 1 :], later, strict=True):
        monkeypatch.setattr(pipeline, function, mock)
    with pytest.raises(pipeline.PipelineError, match=stage) as caught:
        pipeline.run_pipeline(config_path=path)
    assert caught.value.__cause__ is failure
    assert not settings.processed_dir.exists()
    for mock in later:
        mock.assert_not_called()


@pytest.mark.parametrize("operation", ["parquet", "metadata", "pointer"])
def test_failed_publication_protects_last_good_version(frozen, monkeypatch, operation):
    path, settings = frozen
    good = pipeline.run_pipeline(config_path=path)
    files = (good.current_path, good.dataset_path, good.metadata_path)
    before = {file: file.read_bytes() for file in files}
    error = OSError("publication failed")
    target, name = {
        "parquet": (pd.DataFrame, "to_parquet"),
        "metadata": (pipeline, "_write_json"),
        "pointer": (Path, "replace"),
    }[operation]
    monkeypatch.setattr(target, name, Mock(side_effect=error))
    with pytest.raises(pipeline.PipelineError, match="publication") as caught:
        pipeline.run_pipeline(config_path=path)
    assert caught.value.__cause__ is error
    assert all(file.read_bytes() == before[file] for file in files)
    assert list((settings.processed_dir / "runs").iterdir()) == [
        good.dataset_path.parent
    ]
    assert not list(settings.processed_dir.glob(".pending-*"))
    pd.testing.assert_frame_equal(
        pd.read_parquet(good.dataset_path), good.frame.reset_index(drop=True)
    )


@pytest.mark.parametrize(
    ("key", "filename"),
    [
        ("output_filename", "../escape.parquet"),
        ("output_filename", "rapport.json"),
        ("metadata_filename", "sub/file.json"),
        ("metadata_filename", "NUL.json"),
    ],
)
def test_invalid_output_config(frozen, key, filename):
    path, settings = frozen
    text = path.read_text(encoding="utf-8").splitlines()
    path.write_text(
        "\n".join(
            f'{key} = "{filename}"' if row.startswith(key) else row for row in text
        ),
        encoding="utf-8",
    )
    with pytest.raises(pipeline.PipelineError, match="configuration"):
        pipeline.run_pipeline(config_path=path)
    assert not settings.processed_dir.exists()


@pytest.mark.parametrize(
    "options,mode",
    [
        ([], "frozen"),
        (["--source", "frozen"], "frozen"),
        (["--source", "scheduled"], "scheduled"),
    ],
)
def test_cli_modes(monkeypatch, options, mode):
    run = Mock()
    monkeypatch.setattr(pipeline, "run_pipeline", run)
    assert pipeline.main([*options, "--config", "my.toml"]) == 0
    run.assert_called_once_with(mode=mode, config_path=Path("my.toml"))


def test_cli_invalid_mode_and_unauthorized_live(frozen):
    path, settings = frozen
    with pytest.raises(SystemExit) as caught:
        pipeline.main(["--source", "invalid"])
    assert caught.value.code == 2
    assert pipeline.main(["--source", "live", "--config", str(path)]) == 1
    assert not settings.processed_dir.exists()


def test_live_pipeline_publishes_all_sources_and_retains_last_good_on_failure(
    frozen, monkeypatch
):
    path, settings = frozen
    config = path.read_text(encoding="utf-8")
    adapters = importlib.import_module("rentalmarketmarseille.ingest")
    source_dir = path.parent / "config" / "sources"
    source_dir.mkdir(parents=True)
    for source, file in settings.frozen_paths.items():
        config = config.replace(f"{source} = false", f"{source} = true")
        filename = f"{source}.toml"
        (source_dir / filename).write_bytes(
            (DEFAULT_CONFIG_PATH.parent / "config" / "sources" / filename).read_bytes()
        )
        frame, _ = load_frozen(source, file)
        monkeypatch.setattr(adapters, f"fetch_{source}", Mock(return_value=frame))
    path.write_text(config, encoding="utf-8")

    result = pipeline.run_pipeline("live", config_path=path)
    assert result.frame.shape[0] == 3
    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert {
        source: item["mode"] for source, item in metadata["sources"].items()
    } == dict.fromkeys(settings.frozen_paths, "live")
    manifest_path = Path(metadata["ingestion"]["manifest_path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["sources"] == metadata["sources"]

    prior = {
        file: file.read_bytes()
        for file in (result.current_path, result.dataset_path, result.metadata_path)
    }
    adapters.fetch_paruvendu.side_effect = ParuvenduCollectionError(
        "Incomplete ParuVendu run"
    )
    with pytest.raises(
        pipeline.PipelineError, match="ingestion: paruvendu.*Incomplete ParuVendu run"
    ):
        pipeline.run_pipeline("live", config_path=path)
    assert all(file.read_bytes() == contents for file, contents in prior.items())
    assert list(settings.raw_dir.iterdir()) == [manifest_path.parent]


def test_import_does_not_run_pipeline(monkeypatch):
    module = importlib.import_module("rentalmarketmarseille.ingest")
    acquire = Mock(side_effect=AssertionError("import started acquisition"))
    with monkeypatch.context() as patch:
        patch.setattr(module, "ingest", acquire)
        importlib.reload(pipeline)
        acquire.assert_not_called()
    importlib.reload(pipeline)
