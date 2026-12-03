from __future__ import annotations

from base64 import b64decode
from datetime import date, datetime, time, timedelta, timezone
from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ioos_erddap_radial_viewer import (
    combine_uwls,
    crossing_angle_points,
    discover_radial_datasets,
    discover_sweep_times,
    evaluate_radial_qc,
    fetch_radials,
    plot_radial_qc_arrows,
)

UTC = timezone.utc
SITE_CODES = ("FIT", "FAU", "UM", "USF")
FLAG_LABELS = {1: "Pass", 2: "Not evaluated", 3: "Suspect", 4: "Fail"}
FLAG_COLORS = {"Pass": "#2ca25f", "Not evaluated": "#969696", "Suspect": "#f0ad00", "Fail": "#d73027"}

st.set_page_config(page_title="SECOORA Radial QC Viewer (experimental)", layout="wide")
logo_image = (
    BytesIO(b64decode(Path("COTECH_Logo1_darkmode3.png.b64").read_text()))
    if st.context.theme.type == "dark"
    else "COTECH_Logo1_trans.png"
)
st.markdown(
    """
    <style>
    div[data-testid="stImage"] img {
        width: 260px !important;
        max-width: 100% !important;
        height: auto !important;
    }
    @media (max-width: 640px) {
        div[data-testid="stImage"] img {
            width: 40vw !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.image(logo_image, width=420)
st.title("SECOORA Radial QC and Total Vectors (experimental)")
st.caption("Inspect QC on individual radial files and combine selected radars into hourly total vectors.")
st.link_button("Open SECOORA HFR QC archive Google Sheet", "https://docs.google.com/spreadsheets/d/1XlhNMHv6NbnEEtRKtrVXPgJMc1JOT6fPjAafTE-cyjI/edit?usp=sharing")
st.caption('Credits: [NOAA IOOS HFRNet](https://github.com/ioos/hfrnet-rtv) · [HFRadarPy](https://github.com/rowg/HFRadarPy)')


@st.cache_data(ttl=900, show_spinner=False)
def get_datasets() -> pd.DataFrame:
    return discover_radial_datasets(SITE_CODES)


@st.cache_data(ttl=300, show_spinner=False)
def get_times(dataset_id: str, start_iso: str, end_iso: str) -> list[pd.Timestamp]:
    return discover_sweep_times(dataset_id, pd.Timestamp(start_iso), pd.Timestamp(end_iso))


@st.cache_data(ttl=300, show_spinner=False)
def get_sweep(dataset_id: str, timestamp_iso: str) -> pd.DataFrame:
    sweep_time = pd.Timestamp(timestamp_iso)
    return fetch_radials(dataset_id, sweep_time, sweep_time)


def dataset_site_code(dataset_id: str) -> str:
    prefix = dataset_id.split("_", 1)[0].upper()
    return "UM" if prefix == "UMIAMI" else prefix


def dataset_label(row) -> str:
    return f"{row['datasetid']} · {row['title']}"


def discover_datasets():
    try:
        result = get_datasets().copy()
    except Exception as exc:
        st.error(f"Could not load the IOOS ERDDAP catalog: {exc}")
        st.stop()
    result["site_code"] = result.datasetid.map(dataset_site_code)
    return result[result.site_code.isin(SITE_CODES)].reset_index(drop=True)


def evaluate(data: pd.DataFrame, previous: pd.DataFrame | None, settings: dict) -> pd.DataFrame:
    return evaluate_radial_qc(data, previous=previous, **settings)


def add_crossing_angles(fig, data: pd.DataFrame, proximity_km: float):
    points = crossing_angle_points(
        [group for _, group in data.groupby("dataset_id")],
        proximity_km=proximity_km,
    )
    if points.empty:
        return
    fig.add_trace(go.Scattermap(
        lon=points.lon, lat=points.lat, mode="markers",
        marker={"size": 7, "color": points.angle, "colorscale": "Turbo", "cmin": 0,
                 "cmax": 90, "showscale": True, "colorbar": {"title": "Crossing angle°"}},
        name="Radial crossing angle", customdata=points[["angle", "dataset_a", "dataset_b"]],
        hovertemplate="Crossing angle: %{customdata[0]:.1f}°<br>%{customdata[1]} / %{customdata[2]}<extra></extra>",
    ))


datasets = discover_datasets()
if datasets.empty:
    st.error("No radial datasets were found for FIT, FAU, UM/UMiami, or USF.")
    st.stop()

with st.sidebar:
    st.header("Workflow")
    workflow = st.radio("Choose view", ("Individual radial QC", "Hourly total vectors"))
    vector_settings = {}
    if workflow == "Hourly total vectors":
        labels = {row.datasetid: dataset_label(row) for _, row in datasets.iterrows()}
        st.header("Select radars")
        selected_datasets = st.multiselect(
            "Contributing radar sites", datasets.datasetid.tolist(),
            format_func=lambda value: labels[value],
            help="Select two or more radial datasets whose coverage overlaps in space and time.",
        )
        vector_date = st.date_input("Center date (UTC)", value=datetime.now(UTC).date(), key="vector_date")
        vector_time = st.time_input("Center hour (UTC)", value=time(datetime.now(UTC).hour, 0), key="vector_time")
        vector_settings["exclude_primary_fails"] = st.checkbox("Exclude PRIMARY-fail radials from vectors", value=False, help="Excludes radial observations with PRIM = 4 (Fail). A radial receives this flag when at least one evaluated QC test marks it as a failure.")
        vector_settings["highlight_fail_affected"] = st.checkbox("Highlight fail-affected vectors", value=False, disabled=not vector_settings["exclude_primary_fails"], help="Available when checking \"Exclude PRIMARY-fail radials from vectors.\" Highlights vectors in pink that were removed or modified (changes in speed/direction) from the exclusion of QC-failed radial observations. Hover over pink vectors to see more details.")
        vector_lookup = st.button("Find Radials and Generate Plot", type="primary", use_container_width=True)
    elif workflow == "Individual radial QC":
        st.header("Select radial")
        selected_site = st.selectbox("Operator", SITE_CODES)
        site_datasets = datasets[datasets.site_code == selected_site].sort_values("datasetid")
        if site_datasets.empty:
            st.warning(f"No radial datasets are currently listed for {selected_site}.")
            st.stop()
        selected_dataset = st.selectbox(
            "Radar site", site_datasets.datasetid.tolist(),
            format_func=lambda value: dataset_label(site_datasets.loc[site_datasets.datasetid == value].iloc[0]),
        )
        selected_date = st.date_input("UTC date", value=datetime.now(UTC).date())
        lookup = st.button("Find Radials and Generate Plot", type="primary", use_container_width=True)
    qc_labels = {
        "PRIM": "PRIM - Primary flag",
        "Q202": "Q202 - Maximum velocity",
        "Q203": "Q203 - Valid location",
        "Q205": "Q205 - Spatial median",
        "Q206": "Q206 - Temporal gradient",
    }
    qc_column = st.selectbox(
        "Color radial arrows by", tuple(qc_labels),
        format_func=lambda code: qc_labels[code],
    )
    radial_arrow_minutes = st.slider("Radial arrow length scale", 1, 120, 60)

    if workflow == "Hourly total vectors":
        st.header("Vector parameters")
        vector_presets = {
            "IOOS HFRNet 2 km (USEGC)": {"spacing_km": 2.0, "search_radius_km": 3.0, "max_radial_speed": 300.0, "max_total_speed": 300.0, "min_radials": 3, "min_sites": 2, "max_hdop": 1.25},
            "IOOS HFRNet 6 km (USEGC)": {"spacing_km": 6.0, "search_radius_km": 10.0, "max_radial_speed": 300.0, "max_total_speed": 300.0, "min_radials": 3, "min_sites": 2, "max_hdop": 1.25},
            "Custom": {"spacing_km": 2.0, "search_radius_km": 3.0, "max_radial_speed": 300.0, "max_total_speed": 300.0, "min_radials": 3, "min_sites": 2, "max_hdop": 999.0},
        }
        vector_keys = {"IOOS HFRNet 2 km (USEGC)": "usegc_2km", "IOOS HFRNet 6 km (USEGC)": "usegc_6km", "Custom": "custom"}
        vector_profile = st.selectbox("Vector settings preset", tuple(vector_presets), key="vector_profile")
        vector_defaults = vector_presets[vector_profile]
        vector_key = vector_keys[vector_profile]
        st.caption("IOOS HFRNet USEGC input parameters. Total vectors use this app’s exploratory grid placement and time pooling, so they are not an exact HFRadarPy/HFRNet product reproduction.")
        with st.expander("Edit vector and input settings", expanded=False):
            vector_settings["spacing_km"] = st.number_input("Vector grid spacing (km)", min_value=0.5, value=vector_defaults["spacing_km"], step=0.5, key=f"{vector_key}_spacing_km")
            vector_settings["search_radius_km"] = st.number_input("Radial search radius (km)", min_value=0.5, value=vector_defaults["search_radius_km"], step=0.5, key=f"{vector_key}_search_radius_km")
            vector_settings["max_radial_speed"] = st.number_input("Maximum radial speed (cm/s)", min_value=0.0, value=vector_defaults["max_radial_speed"], step=10.0, key=f"{vector_key}_max_radial_speed")
            vector_settings["max_total_speed"] = st.number_input("Maximum total-vector speed (cm/s)", min_value=0.0, value=vector_defaults["max_total_speed"], step=10.0, key=f"{vector_key}_max_total_speed")
            vector_settings["min_radials"] = st.number_input("Minimum contributing observations", min_value=2, value=vector_defaults["min_radials"], step=1, key=f"{vector_key}_min_radials")
            vector_settings["min_sites"] = st.number_input("Minimum distinct radars per vector", min_value=2, value=vector_defaults["min_sites"], step=1, key=f"{vector_key}_min_sites")
            vector_settings["max_hdop"] = st.number_input("Maximum HDOP", min_value=0.1, value=vector_defaults["max_hdop"], step=0.05, key=f"{vector_key}_max_hdop")
            vector_settings["show_angles"] = st.checkbox("Show radial crossing angles", value=False)
            vector_settings["angle_proximity_km"] = st.number_input("Crossing-angle match distance (km)", min_value=0.5, value=5.0, step=0.5)
            vector_settings["vector_arrow_minutes"] = st.slider("Total-vector arrow length scale", 1, 120, 60)

    st.header("QC parameters")
    qc_presets = {
        "Gulf Stream QC": {"high_speed": 250.0, "max_speed": 250.0, "spatial_difference": 50.0},
        "Shelf water QC": {"high_speed": 150.0, "max_speed": 150.0, "spatial_difference": 30.0},
        "Custom": {"high_speed": 150.0, "max_speed": 250.0, "spatial_difference": 30.0},
    }
    qc_keys = {"Gulf Stream QC": "gulf_stream", "Shelf water QC": "shelf_water", "Custom": "custom"}
    qc_profile = st.selectbox("Regional QC preset", tuple(qc_presets), key="qc_profile")
    qc_defaults = qc_presets[qc_profile]
    qc_key = qc_keys[qc_profile]
    st.caption("Q202, Q203, Q206, and PRIM follow HFRadarPy behavior where ERDDAP fields allow. Q205 uses HFRadarPy radial-bin logic when angular-resolution metadata is available and falls back to the app’s KD-tree neighborhood approximation when it is absent. Q201 syntax and the default Q203 land mask also require source-file information. Q206 nearest-neighbor matching is optional and off by default.")
    with st.expander("Edit QC thresholds and neighborhood rules", expanded=False):
        high_speed = st.number_input("Q202 warning speed (cm/s)", min_value=0.0, value=qc_defaults["high_speed"], step=5.0, key=f"{qc_key}_high_speed")
        max_speed = st.number_input("Q202 failure speed (cm/s)", min_value=0.0, value=qc_defaults["max_speed"], step=5.0, key=f"{qc_key}_max_speed")
        spatial_difference = st.number_input("Q205 spatial difference (cm/s)", min_value=0.0, value=qc_defaults["spatial_difference"], step=1.0, key=f"{qc_key}_spatial_difference")
        q205_range_factor = st.number_input("Q205 range-cell limit", min_value=0.0, value=2.1, step=0.1)
        q205_bearing_width = st.number_input("Q205 angular limit (degrees)", min_value=0.0, value=10.0, step=1.0)
        q205_neighborhood_radius = st.number_input("Q205 normalized neighborhood radius", min_value=0.1, value=1.0, step=0.1)
        q205_min_neighbors = st.number_input("Q205 minimum neighborhood points", min_value=2, value=3, step=1)
        temporal_warn = st.number_input("Q206 warning difference (cm/s)", min_value=0.0, value=36.0, step=1.0)
        temporal_fail = st.number_input("Q206 failure difference (cm/s)", min_value=0.0, value=54.0, step=1.0)
        temporal_max_gap = st.number_input("Q206 maximum prior-file age (minutes)", min_value=1.0, value=90.0, step=5.0)
        q206_nearest_neighbor = st.checkbox("Use nearest-neighbor matching for Q206", value=False, help="Matches each current radial bin to the nearest range/bearing bin in the latest prior file, without a maximum spatial distance. This can evaluate coverage changes that exact HFRadarPy coordinate matching leaves Not Evaluated.")


if high_speed > max_speed:
    st.error("Q202 warning speed must not exceed its failure speed.")
    st.stop()
if temporal_warn > temporal_fail:
    st.error("Q206 warning difference must not exceed its failure difference.")
    st.stop()

qc_settings = {
    "max_speed": max_speed,
    "high_speed": high_speed,
    "spatial_difference": spatial_difference,
    "temporal_warn": temporal_warn,
    "temporal_fail": temporal_fail,
    "temporal_max_gap_minutes": temporal_max_gap,
    "q206_nearest_neighbor": q206_nearest_neighbor,
    "q203_invalid_mask": 128,
    "q205_range_factor": q205_range_factor,
    "q205_bearing_width": q205_bearing_width,
    "q205_neighborhood_radius": q205_neighborhood_radius,
    "q205_min_neighbors": int(q205_min_neighbors),
}

if workflow == "Individual radial QC":
    st.subheader("Inspect one radial file")
    selected_key = (workflow, selected_dataset, selected_date.isoformat(), float(temporal_max_gap))
    if lookup:
        start = datetime.combine(selected_date, time.min, tzinfo=UTC)
        end = start + timedelta(days=1)
        lookup_start = start - timedelta(minutes=float(temporal_max_gap))
        try:
            with st.spinner("Looking up available timestamps, including Q206 history…"):
                lookup_times = get_times(selected_dataset, lookup_start.isoformat(), end.isoformat())
            times = [value for value in lookup_times if start <= value < end]
            st.session_state["lookup_key"] = selected_key
            st.session_state["available_times"] = times
            st.session_state["lookup_times"] = lookup_times
        except Exception as exc:
            st.error(f"Could not look up radial file times: {exc}")
            st.session_state.pop("lookup_key", None)
            st.session_state.pop("available_times", None)
            st.session_state.pop("lookup_times", None)

    if st.session_state.get("lookup_key") != selected_key:
        st.info("Choose a radar and UTC date on the left, then search its available radial file times. On mobile, expand the menu using the arrow in the upper-left corner.")
        st.stop()
    times = st.session_state.get("available_times", [])
    if not times:
        st.warning("No radial files were found for that radar and date.")
        st.stop()

    selected_time = st.selectbox(
        "Available radial file time (UTC)", list(reversed(times)),
        format_func=lambda value: value.strftime("%Y-%m-%d %H:%M:%S UTC"),
    )
    previous_times = [value for value in st.session_state.get("lookup_times", times) if value < selected_time]
    try:
        with st.spinner("Fetching the selected radial file…"):
            current = get_sweep(selected_dataset, selected_time.isoformat())
        previous = None
        if qc_column in ("PRIM", "Q206") and previous_times:
            with st.spinner("Fetching the preceding radial file for Q206…"):
                previous = get_sweep(selected_dataset, max(previous_times).isoformat())
    except Exception as exc:
        st.error(f"Could not fetch the selected radial file: {exc}")
        st.stop()
    qc = evaluate(current, previous, qc_settings)
    counts = qc[qc_column].map(FLAG_LABELS).value_counts()
    metric_cols = st.columns(4)
    for col, label in zip(metric_cols, ("Pass", "Not evaluated", "Suspect", "Fail")):
        col.metric(label, int(counts.get(label, 0)))
    if qc_column == "PRIM":
        st.caption("PRIM flag codes: 1 = Pass · 2 = Not evaluated · 3 = Suspect · 4 = Fail")
    st.caption(f"{selected_dataset} · {len(qc):,} radial observations · {selected_time.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    st.plotly_chart(
        plot_radial_qc_arrows(qc, qc_column=qc_column, scale_minutes=radial_arrow_minutes),
        use_container_width=True,
    )
    st.download_button(
        "Download this radial file with QC flags (CSV)", qc.to_csv(index=False).encode("utf-8"),
        file_name=f"{selected_dataset}_{selected_time.strftime('%Y%m%dT%H%M%SZ')}_qc.csv".replace("/", "_"),
        mime="text/csv",
    )
    st.caption("Q201 cannot be evaluated from tableDAP rows. Q205/Q206 are local exploratory implementations, not a claim of exact operational QARTOD equivalence.")

else:
    st.subheader("Combine several radial sites into an hourly total-vector map")
    center = datetime.combine(vector_date, vector_time, tzinfo=UTC)
    left, right = center - timedelta(minutes=30), center + timedelta(minutes=30)
    lookup_start, lookup_end = center - timedelta(minutes=30 + float(temporal_max_gap)), center + timedelta(minutes=30, seconds=1)
    vector_key = (workflow, tuple(selected_datasets), center.isoformat(), float(temporal_max_gap))
    if vector_lookup:
        if len(selected_datasets) < 2:
            st.error("Select at least two radar datasets to calculate total vectors.")
        else:
            time_map, lookup_errors = {}, {}
            with st.spinner("Looking up timestamps for the selected radars…"):
                for dataset_id in selected_datasets:
                    try:
                        time_map[dataset_id] = get_times(dataset_id, lookup_start.isoformat(), lookup_end.isoformat())
                    except Exception as exc:
                        lookup_errors[dataset_id] = str(exc)
            st.session_state["vector_lookup_key"] = vector_key
            st.session_state["vector_times"] = time_map
            st.session_state["vector_lookup_errors"] = lookup_errors

    if st.session_state.get("vector_lookup_key") != vector_key:
        st.info("Choose radars and a center date and hour on the left. On mobile, expand the menu using the arrow in the upper-left corner.")
        st.stop()
    time_map = st.session_state.get("vector_times", {})
    lookup_errors = st.session_state.get("vector_lookup_errors", {})
    if lookup_errors:
        with st.expander("Some radars could not be queried"):
            for dataset_id, message in lookup_errors.items():
                st.write(f"**{dataset_id}:** {message}")
    available_by_dataset = {
        dataset_id: [value for value in time_map.get(dataset_id, []) if left <= value <= right]
        for dataset_id in selected_datasets
    }
    if not any(available_by_dataset.values()):
        st.warning("No radial files were found in the selected one-hour window. Try another center hour.")
        st.stop()

    st.write(f"**UTC window:** {left:%Y-%m-%d %H:%M} through {right:%H:%M} · Looking up available radial file times.")
    radial_frames, previous_frames = [], []
    download_errors = []
    need_previous = qc_column in ("PRIM", "Q206") or vector_settings["exclude_primary_fails"]
    with st.spinner("Fetching only the selected-hour radial files…"):
        for dataset_id in selected_datasets:
            for sweep_time in available_by_dataset.get(dataset_id, []):
                try:
                    sweep = get_sweep(dataset_id, sweep_time.isoformat())
                    if not sweep.empty:
                        radial_frames.append(sweep)
                except Exception as exc:
                    download_errors.append(f"{dataset_id} at {sweep_time}: {exc}")
            if need_previous:
                before_window = [value for value in time_map.get(dataset_id, []) if value < left]
                if before_window:
                    try:
                        prior = get_sweep(dataset_id, max(before_window).isoformat())
                        if not prior.empty:
                            previous_frames.append(prior)
                    except Exception as exc:
                        download_errors.append(f"{dataset_id} preceding radial file: {exc}")
    if download_errors:
        with st.expander("Some radial downloads failed"):
            for message in download_errors:
                st.write(message)
    if not radial_frames:
        st.warning("No radial records could be fetched for this hour.")
        st.stop()

    radial_data = pd.concat(radial_frames, ignore_index=True)
    previous_data = pd.concat(previous_frames, ignore_index=True) if previous_frames else None
    qc = evaluate(radial_data, previous_data, qc_settings)
    summary = qc.groupby(["dataset_id", qc_column]).size().rename("observations").reset_index()
    summary[qc_column] = summary[qc_column].map(FLAG_LABELS).fillna("Not evaluated")
    summary = summary.rename(columns={"dataset_id": "Site", qc_column: "Test"})
    summary["total_observations"] = summary.groupby("Site").observations.transform("sum")
    summary["percent"] = (summary.observations / summary["total_observations"] * 100).round(1)
    summary["Observations/Total Observations"] = summary.apply(
        lambda row: f"{int(row['observations']):,}/{int(row['total_observations']):,} ({row['percent']:.1f}%)",
        axis=1,
    )
    summary = summary[["Site", "Test", "Observations/Total Observations"]]
    st.write(f"Fetched {len(radial_frames)} selected radial files across {qc.dataset_id.nunique()} radar datasets; {len(qc):,} radial observations were QC checked.")
    st.dataframe(summary, use_container_width=True, hide_index=True)

    with st.expander("Individual radial-file stats (all tests)"):
        st.caption("Counts and percentages per site and radial-file time for every QC test.")
        radial_flag_order = ("Pass", "Not evaluated", "Suspect", "Fail")
        per_file_stats = []
        for test_code in qc_labels:
            if test_code not in qc.columns:
                continue
            per_test = qc.assign(
                test_code=test_code,
                qc_result=qc[test_code].map(FLAG_LABELS).fillna("Not evaluated"),
            )
            per_test_stats = (
                per_test.groupby(["dataset_id", "time_utc", "test_code", "qc_result"])
                .size()
                .unstack(fill_value=0)
                .reindex(columns=radial_flag_order, fill_value=0)
                .reset_index()
            )
            per_test_stats["Total observations"] = per_test_stats[
                list(radial_flag_order)
            ].sum(axis=1)
            for flag in radial_flag_order:
                per_test_stats[flag] = per_test_stats.apply(
                    lambda row: f"{int(row[flag]):,} ({row[flag] / row['Total observations'] * 100:.1f}%)"
                    if row["Total observations"]
                    else f"{int(row[flag]):,} (0.0%)",
                    axis=1,
                )
            per_test_stats = per_test_stats[
                [
                    "dataset_id",
                    "time_utc",
                    "test_code",
                    "Total observations",
                    *radial_flag_order,
                ]
            ]
            per_file_stats.append(per_test_stats)
        if per_file_stats:
            per_file = pd.concat(per_file_stats, ignore_index=True)
            per_file = per_file.rename(
                columns={
                    "dataset_id": "Site",
                    "time_utc": "Radial file time (UTC)",
                    "test_code": "Test",
                }
            )
            per_file = per_file.sort_values(
                ["Site", "Radial file time (UTC)", "Test"]
            )
            st.dataframe(per_file, use_container_width=True, hide_index=True)

    fig = plot_radial_qc_arrows(
        qc, qc_column=qc_column, scale_minutes=radial_arrow_minutes,
        time_window=f"{left:%Y-%m-%d %H:%M}–{right:%Y-%m-%d %H:%M} UTC",
    )
    if vector_settings["show_angles"]:
        add_crossing_angles(fig, qc, vector_settings["angle_proximity_km"])

    # Filter source observations before grouping or invoking the vector solver.
    excluded_primary_fail_count = int((qc.PRIM == 4).sum()) if vector_settings["exclude_primary_fails"] else 0
    vector_source = qc.loc[qc.PRIM != 4].copy() if vector_settings["exclude_primary_fails"] else qc
    vector_inputs = [group.copy() for _, group in vector_source.groupby("dataset_id") if not group.empty]
    highlight_fail_affected = (
        vector_settings["exclude_primary_fails"] and vector_settings["highlight_fail_affected"]
    )
    if vector_settings["exclude_primary_fails"]:
        st.caption(f"Excluded {excluded_primary_fail_count:,} PRIMARY-fail radial observations before vector estimation. Vectors remain only where the remaining observations meet the count and geometry settings.")

    vector_kwargs = {
        "spacing_km": vector_settings["spacing_km"],
        "search_radius_km": vector_settings["search_radius_km"],
        "min_radials": vector_settings["min_radials"],
        "max_hdop": vector_settings["max_hdop"],
        "min_sites": vector_settings["min_sites"],
        "max_radial_speed": vector_settings["max_radial_speed"],
        "max_total_speed": vector_settings["max_total_speed"],
    }
    original_vectors = pd.DataFrame()
    if highlight_fail_affected:
        original_inputs = [group.copy() for _, group in qc.groupby("dataset_id") if not group.empty]
        original_vectors = combine_uwls(
            original_inputs, **vector_kwargs, track_primary_failures=True
        )
        vectors = combine_uwls(
            vector_inputs, **vector_kwargs, track_primary_failures=True
        )
    else:
        vectors = combine_uwls(vector_inputs, **vector_kwargs)

    affected_vectors = pd.DataFrame()
    if highlight_fail_affected and not original_vectors.empty:
        filtered_cells = (
            set(zip(vectors["_GRID_X"].astype(int), vectors["_GRID_Y"].astype(int)))
            if not vectors.empty else set()
        )
        affected_rows = []
        for _, original in original_vectors.iterrows():
            cell = (int(original["_GRID_X"]), int(original["_GRID_Y"]))
            if cell not in filtered_cells:
                impact_status = "Removed"
            elif int(original["_PRIMARY_FAIL_COUNT"]) > 0:
                impact_status = "Modified"
            else:
                continue
            row = original.copy()
            row["_IMPACT_STATUS"] = impact_status
            affected_rows.append(row)
        if affected_rows:
            affected_vectors = pd.DataFrame(affected_rows)

    # Draw the original result first, so the recalculated black vector remains visible on top.
    if not affected_vectors.empty:
        original_fig = plot_radial_qc_arrows(
            affected_vectors, qc_column=None, scale_minutes=vector_settings["vector_arrow_minutes"],
            color_override="#e75480", layer_name="Original fail-affected vectors", line_width=4,
        )
        for trace in original_fig.data:
            fig.add_trace(trace)

    if vectors.empty:
        st.warning("No total vectors met the coverage, radial-count, and geometry settings. Try more radars, broader vector settings, or an earlier time.")
    else:
        vector_fig = plot_radial_qc_arrows(
            vectors, qc_column=None, scale_minutes=vector_settings["vector_arrow_minutes"],
            color_override="#111111", layer_name="Hourly UWLS total vectors",
        )
        for trace in vector_fig.data:
            fig.add_trace(trace)
        st.write(f"Calculated {len(vectors):,} total vectors · solver: {vectors.attrs.get('solver', 'UWLS')}")
    fig.update_layout(height=760, legend={"orientation": "h"})
    st.plotly_chart(fig, use_container_width=True)
    if not vectors.empty:
        public_vectors = vectors.drop(
            columns=["_GRID_X", "_GRID_Y", "_PRIMARY_FAIL_COUNT"], errors="ignore"
        )
        st.download_button(
            "Download hourly total vectors (CSV)", public_vectors.to_csv(index=False).encode("utf-8"),
            file_name=f"total_vectors_{center.strftime('%Y%m%dT%H%M%SZ')}.csv", mime="text/csv",
        )

    st.download_button(
        "Download QC radials (CSV)", qc.to_csv(index=False).encode("utf-8"),
        file_name=f"SECOORA_radial_qc_{center:%Y%m%dT%H%MZ}.csv", mime="text/csv",
    )
    st.caption("Each contributing radial is evaluated with the same QC settings. Black arrows are UWLS total vectors; colored arrows are radial velocities by the selected QC test. Q201 is unavailable from tableDAP rows.")

