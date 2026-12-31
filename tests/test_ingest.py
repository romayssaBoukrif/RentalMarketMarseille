import hashlib
import json
import subprocess
from dataclasses import replace
from datetime import UTC, date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

import rentalmarketmarseille.ingest as ingestion
from rentalmarketmarseille import snapshots
from rentalmarketmarseille.config import PROJECT_ROOT, load_ingestion_config
from rentalmarketmarseille.ingest import IngestionError, ingest, load_frozen


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "Données test"))
    monkeypatch.setattr(
        ingestion, "fetch_bienici", Mock(side_effect=AssertionError("live"))
    )
    monkeypatch.setattr(
        ingestion, "fetch_pap", Mock(side_effect=AssertionError("live"))
    )
    monkeypatch.setattr(
        ingestion, "fetch_paruvendu", Mock(side_effect=AssertionError("live"))
    )
    result = load_ingestion_config()
    for source, path in result.frozen_paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"id,zipcode,{source}_value\n000123,01200,1\n9223372036854775808123,,\n",
            encoding="utf-8-sig",
        )
    return replace(
        result,
        scheduled=dict.fromkeys(result.scheduled, "frozen"),
        live_allowed=dict.fromkeys(result.live_allowed, False),
    )


def test_frozen_default_preserves_files_values_and_fingerprints(settings):
    before = {
        source: path.read_bytes() for source, path in settings.frozen_paths.items()
    }
    first, second = ingest(), ingest("frozen", settings=settings)
    assert set(first.frames) == set(first.metadata) == set(settings.frozen_paths)
    for source, frame in first.frames.items():
        item = first.metadata[source]
        assert frame.columns.tolist() == ["id", "zipcode", f"{source}_value"]
        assert frame.id.tolist() == ["000123", "9223372036854775808123"]
        assert frame.zipcode.iloc[0] == "01200"
        assert pd.isna(frame.zipcode.iloc[1]) and pd.isna(frame.iloc[1, 2])
        assert item.row_count == 2 and item.mode == "frozen"
        assert item.acquired_on is item.acquisition_started_at is None
        assert item.fingerprint == hashlib.sha256(before[source]).hexdigest()
        assert item.fingerprint == second.metadata[source].fingerprint
        assert item.snapshot_id == second.metadata[source].snapshot_id
        assert settings.frozen_paths[source].read_bytes() == before[source]
    assert first.run_id != second.run_id
    assert first.manifest_path is None and not settings.raw_dir.exists()
    ingestion.fetch_bienici.assert_not_called()
    ingestion.fetch_pap.assert_not_called()


@pytest.mark.parametrize(
    "data", [None, "", "id,zipcode\n", "id,zipcode\n1,2,3\n", 'id\n"unterminated']
)
def test_unusable_frozen_file(settings, data):
    path = settings.frozen_paths["bienici"]
    if data is None:
        path.unlink()
    else:
        path.write_text(data, encoding="utf-8")
    with pytest.raises(IngestionError, match="bienici") as caught:
        ingest(settings=settings)
    assert caught.value.__cause__ is not None
    assert not settings.raw_dir.exists()


def test_live_preflight_requires_authorization_for_every_source(settings):
    with pytest.raises(IngestionError, match="unauthorized"):
        ingest("live", settings=settings)
    authorized = replace(
        settings, live_allowed={**settings.live_allowed, "bienici": True, "pap": True}
    )
    with pytest.raises(IngestionError, match="unauthorized for paruvendu"):
        ingest("live", settings=authorized)
    with pytest.raises(IngestionError, match="Unknown ingestion mode"):
        ingest("invalid", settings=settings)
    ingestion.fetch_bienici.assert_not_called()
    ingestion.fetch_pap.assert_not_called()
    ingestion.fetch_paruvendu.assert_not_called()


@pytest.fixture
def mixed(settings, monkeypatch):
    for source in settings.live_allowed:
        loader = Mock(return_value=object())
        frame = pd.DataFrame(
            {
                "id": ["0001", "0002", "0003"],
                source: ["", pd.NA, "__RENTALMARKET_NULL__"],
            }
        )
        monkeypatch.setattr(ingestion, f"load_{source}_config", loader)
        monkeypatch.setattr(ingestion, f"fetch_{source}", Mock(return_value=frame))
    return replace(
        settings,
        scheduled={**settings.scheduled, "bienici": "live", "pap": "live"},
        live_allowed={**settings.live_allowed, "bienici": True, "pap": True},
        frozen_acquired_on={"paruvendu": date(2025, 5, 1)},
    )


def test_scheduled_uses_only_authorized_active_sources(settings, monkeypatch):
    settings = replace(
        settings,
        scheduled={"bienici": "live", "pap": "excluded", "paruvendu": "live"},
        live_allowed={"bienici": True, "pap": False, "paruvendu": True},
    )
    monkeypatch.setattr(ingestion, "load_frozen", Mock(side_effect=AssertionError))
    for source in ("bienici", "paruvendu"):
        monkeypatch.setattr(ingestion, f"load_{source}_config", Mock())
        monkeypatch.setattr(
            ingestion, f"fetch_{source}", Mock(return_value=pd.DataFrame({"id": [1]}))
        )
    result = ingest("scheduled", settings=settings)
    assert set(result.frames) == set(result.metadata) == {"bienici", "paruvendu"}
    assert json.loads(result.manifest_path.read_bytes())["excluded_sources"] == ["pap"]
    ingestion.fetch_pap.assert_not_called()
    ingestion.load_frozen.assert_not_called()
    ingestion.fetch_bienici.assert_called_once()
    ingestion.fetch_paruvendu.assert_called_once()


def test_all_live_sources_publish_with_provenance(mixed):
    settings = replace(mixed, live_allowed=dict.fromkeys(mixed.live_allowed, True))
    result = ingest("live", settings=settings)
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert set(result.frames) == set(settings.live_allowed)
    for source, entry in result.metadata.items():
        loader = getattr(ingestion, f"load_{source}_config")
        fetch = getattr(ingestion, f"fetch_{source}")
        loader.assert_called_once_with(settings.config_path)
        fetch.assert_called_once_with(loader.return_value)
        assert entry.mode == manifest["sources"][source]["mode"] == "live"
        assert (
            entry.fingerprint
            == hashlib.sha256(entry.snapshot_path.read_bytes()).hexdigest()
        )


def test_incomplete_paruvendu_leaves_no_live_manifest(mixed):
    settings = replace(mixed, live_allowed=dict.fromkeys(mixed.live_allowed, True))
    failure = ingestion.fetch_paruvendu.side_effect = RuntimeError(
        "Incomplete ParuVendu run"
    )
    with pytest.raises(
        IngestionError, match="paruvendu.*Incomplete ParuVendu run"
    ) as caught:
        ingest("live", settings=settings)
    assert caught.value.__cause__ is failure
    assert not settings.raw_dir.exists()


def test_mixed_publishes_only_live_sources_and_preserves_provenance(mixed):
    first = ingest("scheduled", settings=mixed)
    second = ingest("scheduled", settings=mixed)
    assert first.manifest_path is not None
    manifest = json.loads(first.manifest_path.read_text(encoding="utf-8"))
    assert {path.name for path in first.manifest_path.parent.iterdir()} == {
        "bienici.csv",
        "pap.csv",
        mixed.manifest_name,
    }
    assert manifest["status"] == "success"
    assert manifest["sources"]["paruvendu"]["acquired_on"] == "2025-05-01"
    assert first.metadata["paruvendu"].snapshot_path == mixed.frozen_paths["paruvendu"]
    for source in ("bienici", "pap"):
        loader = getattr(ingestion, f"load_{source}_config")
        fetch = getattr(ingestion, f"fetch_{source}")
        loader.assert_called_with(mixed.config_path)
        fetch.assert_called_with(loader.return_value)
        assert first.frames[source] is fetch.return_value
        entry = first.metadata[source]
        assert entry.acquisition_started_at.tzinfo == UTC
        assert entry.acquisition_started_at <= entry.acquisition_finished_at
        assert entry.fingerprint == second.metadata[source].fingerprint
        assert entry.snapshot_id != second.metadata[source].snapshot_id
        replay, provenance = load_frozen(
            source, entry.snapshot_path, manifest_path=first.manifest_path
        )
        assert replay[source].iloc[0] == "" and pd.isna(replay[source].iloc[1])
        assert replay[source].iloc[2] == "__RENTALMARKET_NULL__"
        assert provenance.original_run_id == first.run_id
        assert provenance.snapshot_id == entry.snapshot_id
        assert provenance.acquired_on == entry.acquired_on
        assert provenance.acquisition_started_at == entry.acquisition_started_at
    assert len(list(mixed.raw_dir.iterdir())) == 2


@pytest.mark.parametrize("empty", [False, True])
def test_failed_second_collector_has_no_fallback_or_snapshot(mixed, empty):
    failure = RuntimeError("failed")
    if empty:
        ingestion.fetch_pap.return_value = pd.DataFrame()
    else:
        ingestion.fetch_pap.side_effect = failure
    with pytest.raises(IngestionError, match="pap") as caught:
        ingest("scheduled", settings=mixed)
    assert caught.value.__cause__ is (None if empty else failure)
    ingestion.fetch_bienici.assert_called_once()
    assert not mixed.raw_dir.exists()


def test_failed_manifest_write_cleans_temporary_output(mixed, monkeypatch):
    write = Path.write_text

    def fail_manifest(path, *args, **kwargs):
        if path.name == mixed.manifest_name:
            raise OSError("disk failure")
        return write(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_manifest)
    with pytest.raises(IngestionError, match="publication") as caught:
        ingest("scheduled", settings=mixed)
    assert isinstance(caught.value.__cause__, OSError)
    assert list(mixed.raw_dir.iterdir()) == []


def test_existing_snapshot_is_immutable(mixed, monkeypatch):
    monkeypatch.setattr(ingestion, "uuid4", lambda: SimpleNamespace(hex="same-run"))
    first = ingest("scheduled", settings=mixed)
    before = first.manifest_path.read_bytes()
    ingestion.fetch_bienici.return_value = pd.DataFrame({"id": ["new"]})
    with pytest.raises(IngestionError, match="publication"):
        ingest("scheduled", settings=mixed)
    assert first.manifest_path.read_bytes() == before


def test_changed_live_data_changes_fingerprint(mixed):
    first = ingest("scheduled", settings=mixed)
    ingestion.fetch_bienici.return_value = pd.DataFrame({"id": ["new"]})
    second = ingest("scheduled", settings=mixed)
    assert (
        first.metadata["bienici"].fingerprint != second.metadata["bienici"].fingerprint
    )


def test_publication_retries_transient_windows_rename_failure(mixed, monkeypatch):
    rename = Path.rename
    failure = PermissionError("Temporary file sharing failure")
    failure.winerror = 5
    attempts = Mock(side_effect=[failure, None])

    def temporarily_locked(path, destination):
        attempts()
        return rename(path, destination)

    monkeypatch.setattr(snapshots, "sleep", Mock())
    monkeypatch.setattr(Path, "rename", temporarily_locked)
    batch = ingest("scheduled", settings=mixed)
    assert batch.manifest_path.is_file()
    assert attempts.call_count == 2
    snapshots.sleep.assert_called_once()


def test_default_generated_directories_are_git_ignored():
    subprocess.run(
        [
            "git",
            "check-ignore",
            "data/raw/example/metadata.json",
            "data/processed/example.csv",
        ],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
    )
