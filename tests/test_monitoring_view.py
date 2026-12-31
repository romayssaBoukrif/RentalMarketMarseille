"""Offline monitoring navigation and publication contracts."""

import json

import pytest
from test_market_overview import dashboard as dashboard  # noqa: PLC0414
from test_market_overview import listings as listings  # noqa: PLC0414

from rentalmarketmarseille.drift import ColumnDriftResult, DriftReport
from rentalmarketmarseille.monitoring import CheckResult, MonitoringReport

STAMP = "2026-12-05T05:30:00+00:00"


@pytest.fixture
def report():
    quality = MonitoringReport(
        checked_at=STAMP,
        run_id="test-run",
        status="ok",
        checks=(
            CheckResult(
                "freshness:bienici", "freshness", "ok", "Recent", "bienici", 2, 7
            ),
            CheckResult(
                "completeness:source_rows:bienici",
                "completeness",
                "ok",
                "Present",
                "bienici",
                3,
                2,
            ),
            CheckResult(
                "completeness:final_rows",
                "completeness",
                "ok",
                "Valid",
                value=5,
                threshold=4,
            ),
            CheckResult(
                "completeness:drop_rate",
                "completeness",
                "ok",
                "Valid",
                value=0,
                threshold=0.25,
            ),
            CheckResult(
                "completeness:missingness:surface_m2",
                "completeness",
                "ok",
                "Valid",
                value=0.015,
                threshold=0.05,
            ),
            CheckResult(
                "completeness:estimated_charges", "completeness", "ok", "Unknown"
            ),
        ),
    )
    drift = DriftReport(
        generated_at=STAMP,
        method="wasserstein",
        threshold=0.1,
        status="warning",
        results=tuple(
            ColumnDriftResult(
                source=source,
                column="surface_m2",
                method="wasserstein",
                threshold=0.1,
                status=status,
                drift_score=score,
                drift_detected=status == "warning",
                reference_size=0 if score is None else 42,
                current_size=35,
                reference_date=None if score is None else "2026-11-30",
                current_date="2026-12-03" if score is not None else None,
                message="",
            )
            for source, status, score in (
                ("bienici", "warning", 0.17),
                ("pap", "skipped_frozen", None),
                ("paruvendu", "insufficient_history", None),
                ("bienici", "ok", 0.0),
            )
        ),
    )
    return {
        "run_id": quality.run_id,
        "status": quality.status,
        "blocking": False,
        "monitoring": quality.to_dict(),
        "drift": drift.to_dict(),
    }


@pytest.fixture
def open_view(dashboard, listings, tmp_path):
    def start(report=None, **metadata):
        app = dashboard(
            listings.iloc[:5], row_counts={"raw": 6, "final": 5}, **metadata
        )
        if report is not None:
            (tmp_path / "published" / "monitoring.json").write_text(
                json.dumps(report), encoding="utf-8"
            )
        app.sidebar.button(key="nav_Monitoring").click().run()
        assert not app.exception and not app.error
        assert app.title[0].value == "Monitoring"
        assert not app.sidebar.multiselect and not app.sidebar.slider
        return app

    return start


def test_snapshot_and_drift_are_independent(open_view, report):
    app = open_view(
        report,
        sources={
            "bienici": {"mode": "live", "acquired_on": "2026-12-03", "row_count": 3},
            "pap": {"mode": "frozen", "acquired_on": None, "row_count": 2},
            "other": {"status": "excluded", "row_count": 0},
        },
    )
    assert [m.value for m in app.metric] == [
        "05 Dec 2026",
        "OK",
        "Warning",
        "5",
        "0",
        "0",
    ]
    assert (
        "unavailable" in app.caption[0].value and "refresh.yml" in app.caption[0].value
    )
    sources, quality, drift = [table.value for table in app.dataframe]
    assert sources["Age (days)"].tolist() == ["2", "N/A", "N/A"]
    assert sources.iloc[0]["Acquired"] == "2026-12-03"
    pap = sources.iloc[1]
    assert pap["Mode"] == "Frozen · historical" and pap["Acquired"] == "Unknown"
    assert (
        sources.iloc[2]["Freshness"] == "Excluded" and sources.iloc[2]["Ads"] == "N/A"
    )
    assert quality.Value.tolist() == ["6", "3", "5", "0.00%", "1.50%", "N/A"]
    assert quality.Threshold.tolist() == ["N/A", "2", "4", "25.00%", "5.00%", "N/A"]
    assert drift["Score"].dropna().tolist() == [0.17, 0.0]
    assert drift["Status"].str[0].tolist() == [
        "Warning",
        "Skipped frozen",
        "Insufficient history",
        "OK",
    ]
    assert drift["Reference ads"].tolist() == ["42", "0", "0", "42"]
    assert drift["Current ads"].tolist() == ["35"] * 4
    assert drift.iloc[1]["Reference date"] == "Unknown (historical snapshot)"
    assert drift.iloc[1]["Current date"] == "Unknown (historical snapshot)"
    assert drift.iloc[0]["Reference date"] == "2026-11-30"
    assert drift.iloc[0]["Current date"] == "2026-12-03"
    assert "Drift warnings" in app.warning[0].value
    app.sidebar.button(key="nav_Market Overview").click().run()
    assert not app.exception and len(app.metric) == 5


def test_drift_presentation(open_view, report):
    results = report["drift"]["results"]
    results[0].update(column="price_total_eur", drift_score=0.170056)
    results[2]["column"] = "price_per_m2"
    results[3]["column"] = "other"
    app = open_view(report, mode="frozen", reference_mode="live")
    assert any(
        "Reference mode: Live · Current mode: Frozen" in c.value for c in app.caption
    )
    table = app.dataframe[-1]
    assert table.value["Variable"].tolist() == [
        "Total rent (€)",
        "Surface (m²)",
        "Rent per m² (€)",
        "other",
    ]
    assert table.value["Score"].iloc[0] == 0.170056
    assert table.value["Threshold"].iloc[0] == "0.1"
    assert json.loads(table.proto.columns)["Score"]["type_config"]["format"] == "%.4f"


@pytest.mark.parametrize(
    ("status", "severity", "warnings", "failures"),
    [("warning", "warning", 1, 0), ("failure", "blocking", 0, 1)],
)
def test_quality_outcomes(open_view, report, status, severity, warnings, failures):
    report.update(status=status, blocking=bool(failures))
    quality = report["monitoring"]
    quality.update(status=status, warning_count=warnings, blocking_count=failures)
    quality["checks"][1]["severity"] = severity
    app = open_view(report)
    assert app.metric[1].value == status.capitalize()
    assert [m.value for m in app.metric[-2:]] == [str(warnings), str(failures)]
    assert app.dataframe[1].value.iloc[1]["Status"] == severity.capitalize()


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("missing", "No monitoring report"),
        ("invalid", "invalid"),
        ("broken", "Invalid"),
        ("stale", "Outdated"),
        ("mismatch", "run ID"),
        ("nested", "run ID"),
    ],
)
def test_unavailable_reports(open_view, report, tmp_path, problem, message):
    if problem == "stale":
        report["monitoring"]["checked_at"] = "2026-12-02T00:00:00Z"
    elif problem == "mismatch":
        report["run_id"] = "old"
    elif problem == "nested":
        report["monitoring"]["run_id"] = "old"
    elif problem == "broken":
        report["drift"]["results"] = [None]
    app = open_view(None if problem == "missing" else report)
    if problem == "invalid":
        (tmp_path / "published" / "monitoring.json").write_text("{", encoding="utf-8")
        app.run()
    assert not app.exception and message in app.warning[0].value
    assert app.metric[1].value == app.metric[2].value == "N/A"
    assert len(app.dataframe) == 1


def test_processed_report_is_local_to_run(open_view, report, tmp_path):
    app = open_view(report)
    published = tmp_path / "published"
    processed = tmp_path / "processed"
    run = processed / "runs" / "test-run"
    run.mkdir(parents=True)
    pointer = {}
    for file in published.iterdir():
        if file.name == "monitoring.json":
            continue
        target = run / file.name
        target.write_bytes(file.read_bytes())
        key = "metadata_path" if file.suffix == ".json" else "dataset_path"
        pointer[key] = target.relative_to(processed).as_posix()
    (processed / "current.json").write_text(json.dumps(pointer), encoding="utf-8")
    app.run()
    assert "Published" in app.sidebar.markdown[0].value
    assert app.metric[1].value == "OK"
    (published / "metadata.json").unlink()
    app.run()
    assert "Local processed" in app.sidebar.markdown[0].value
    assert "No monitoring report" in app.warning[0].value
    (run / "monitoring.json").write_text(json.dumps(report), encoding="utf-8")
    app.run()
    assert not app.exception and app.metric[1].value == "OK"


def test_scheduled_exclusion(open_view, report):
    app = open_view(
        report,
        excluded_sources=["pap"],
        sources={
            "bienici": {"mode": "live", "row_count": 3},
            "paruvendu": {"mode": "live", "row_count": 2},
        },
    )
    pap = app.dataframe[0].value.set_index("Source").loc["PAP"]
    assert pap["Mode"] == pap["Freshness"] == "Excluded"
    assert pap["Ads"] == pap["Age (days)"] == "N/A"
    assert pap["Acquired"] == "N/A"
    assert "Scheduled" in app.sidebar.markdown[0].value


def test_report_for_different_parquet_is_not_displayed(open_view, report):
    report["dataset_fingerprint"] = "0" * 64
    app = open_view(report)
    assert "fingerprint" in app.warning[0].value
    assert len(app.dataframe) == 1
