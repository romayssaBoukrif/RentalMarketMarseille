"""Read the diagnostics shipped with the active snapshot."""

from pathlib import Path

import pandas as pd
import streamlit as st
from market_overview import PORTAL_LABELS

from rentalmarketmarseille.publication import load_report, utc_timestamp

WORKFLOW = "https://github.com/romayssaBoukrif/RentalMarketMarseille/actions/workflows/refresh.yml"
NA = "N/A"
DRIFT_LABELS = {
    "price_total_eur": "Total rent (€)",
    "surface_m2": "Surface (m²)",
    "price_per_m2": "Rent per m² (€)",
}
HISTORICAL_DATE = "Unknown (historical snapshot)"
STATUS_COLORS = {
    "ok": "green",
    "warning": "orange",
    "failure": "red",
    "insufficient_history": "blue",
    "skipped_frozen": "gray",
}
RATE_LABELS = {
    "drop_rate": "Drop rate",
    "duplicate_candidates": "Cross-source duplicate candidates",
    "estimated_charges": "Estimated charges",
    "missingness": "Missing values",
}


def _status(value):
    if value == "ok":
        return "OK"
    return str(value).replace("_", " ").capitalize() if value else NA


def _status_card(label, status):
    color = STATUS_COLORS.get(status, "gray")
    st.metric(f":{color}-badge[{label}]", _status(status), border=True)


def _number(value, *, rate=False):
    if not isinstance(value, (int, float)):
        return NA
    return f"{value:.2%}" if rate else f"{value:,}"


def _excluded(info):
    return "excluded" in (info.get("mode"), info.get("status"))


def _sources(metadata, checks):
    freshness = {c.get("source"): c for c in checks if c.get("category") == "freshness"}
    sources = dict(metadata.get("sources", {}))
    for name in metadata.get("excluded_sources", []):
        sources[name] = {"mode": "excluded"}
    rows = []
    for name in dict.fromkeys([*sources, *freshness]):
        info = sources.get(name, {})
        check = freshness.get(name, {})
        mode = info.get("mode")
        excluded = _excluded(info)
        acquired = utc_timestamp(info.get("acquired_on"))
        rows.append(
            {
                "Source": PORTAL_LABELS.get(name, name),
                "Mode": "Frozen · historical" if mode == "frozen" else _status(mode),
                "Acquired": NA
                if excluded
                else acquired.date().isoformat()
                if acquired
                else "Unknown",
                "Age (days)": _number(check.get("value"))
                if acquired and not excluded
                else NA,
                "Ads": NA if excluded else _number(info.get("row_count")),
                "Freshness": "Excluded" if excluded else _status(check.get("severity")),
            }
        )
    return rows


def _quality(metadata, checks):
    counts = metadata.get("row_counts", {})
    rows = [
        {
            "Check": "Raw rows",
            "Value": _number(counts.get("raw")),
            "Threshold": NA,
            "Status": NA,
        }
    ]
    labels = {
        "source_present": "Source present",
        "source_rows": "Source rows",
        "final_rows": "Final rows",
        "column": "Required column",
        **RATE_LABELS,
    }
    for check in checks:
        if check.get("category") != "completeness":
            continue
        _, _, suffix = check["name"].partition(":")
        kind, _, detail = suffix.partition(":")
        if detail in metadata.get("excluded_sources", ()) or _excluded(
            metadata.get("sources", {}).get(detail, {})
        ):
            continue
        label = labels.get(kind, _status(kind))
        if detail:
            label += f" · {PORTAL_LABELS.get(detail, detail)}"
        rows.append(
            {
                "Check": label,
                "Value": _number(check.get("value"), rate=kind in RATE_LABELS),
                "Threshold": _number(check.get("threshold"), rate=kind in RATE_LABELS),
                "Status": _status(check.get("severity")),
            }
        )
    return rows


def _drift(results, metadata):
    sources = metadata.get("sources", {})
    return [
        {
            "Source": PORTAL_LABELS.get(r.get("source"), r.get("source") or NA),
            "Variable": DRIFT_LABELS.get(r["column"], r["column"]),
            "Status": [_status(r.get("status"))],
            "Method": r.get("method") or NA,
            "Score": r.get("drift_score"),
            "Threshold": _number(r.get("threshold")),
            "Reference date": r.get("reference_date") or HISTORICAL_DATE,
            "Current date": r.get("current_date")
            or (
                HISTORICAL_DATE
                if sources.get(r.get("source"), {}).get("mode", metadata.get("mode"))
                == "frozen"
                else "Unknown"
            ),
            "Reference ads": _number(r.get("reference_size")),
            "Current ads": _number(r.get("current_size")),
        }
        for r in results
    ]


def render_monitoring(metadata_path: Path, metadata: dict, *, published: bool) -> None:
    st.caption(f"Latest refresh attempt unavailable · [View refresh runs]({WORKFLOW})")
    event = "Last successful publication" if published else "Local run completed"
    stamp = utc_timestamp(
        metadata.get("published_at") if published else metadata.get("finished_at")
    )
    try:
        report = load_report(metadata_path, metadata)
    except (ValueError, TypeError) as exc:
        st.warning(str(exc))
        report = {}

    quality = report.get("monitoring", {})
    drift = report.get("drift", {})
    checks = quality.get("checks", [])
    counts = metadata.get("row_counts", {})
    with st.container(horizontal=True):
        st.metric(
            event,
            stamp.strftime("%d %b %Y") if stamp else NA,
            border=True,
        )
        _status_card("Data quality", quality.get("status"))
        _status_card("Drift", drift.get("status"))
    with st.container(horizontal=True):
        st.metric("Final ads", _number(counts.get("final")), border=True)
        st.metric(
            "Quality warnings", _number(quality.get("warning_count")), border=True
        )
        st.metric(
            "Blocking failures", _number(quality.get("blocking_count")), border=True
        )

    if report:
        checked = utc_timestamp(quality["checked_at"])
        generated = utc_timestamp(drift["generated_at"])
        st.caption(
            f"Quality and source ages checked {checked:%d %b %Y at %H:%M} UTC · "
            f"Drift report generated {generated:%d %b %Y at %H:%M} UTC"
        )
    st.subheader("Source freshness")
    sources = _sources(metadata, checks)
    if sources:
        st.dataframe(pd.DataFrame(sources), hide_index=True, width="stretch")
    else:
        st.caption("Source details unavailable.")
    if not report:
        return

    st.subheader("Data quality")
    st.dataframe(
        pd.DataFrame(_quality(metadata, checks)),
        hide_index=True,
        width="stretch",
        height="content",
    )

    st.subheader("Drift detection")
    st.caption(
        "Drift warnings flag distribution changes. They do not prove the data is invalid or block publication."
    )
    if drift.get("warning_count"):
        st.warning(f"Drift warnings: {drift['warning_count']}")
    if drift["results"]:
        reference = drift.get("reference_mode") or metadata.get("reference_mode")
        current = metadata.get("mode")
        if reference or current:
            st.caption(
                f"Reference mode: {_status(reference)} · Current mode: {_status(current)}"
            )
        st.dataframe(
            pd.DataFrame(_drift(drift["results"], metadata)),
            column_config={
                "Status": st.column_config.MultiselectColumn(
                    options=[_status(status) for status in STATUS_COLORS],
                    color=list(STATUS_COLORS.values()),
                ),
                "Score": st.column_config.NumberColumn(format="%.4f"),
            },
            placeholder=NA,
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("No drift results available.")
