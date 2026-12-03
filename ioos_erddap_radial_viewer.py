"""Helpers for the interactive IOOS ERDDAP radial QC notebook.

Reads ERDDAP tableDAP rows directly; it does not create or modify source files.
"""

from __future__ import annotations

from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

ERDDAP = "https://hfradar.ioos.us/erddap"
SITE_CODES = ("FIT", "FAU", "UM", "USF")
USER_AGENT = "SECOORA-Radial-QC-Viewer/1.0 (research use)"


def discover_radial_datasets(site_codes=SITE_CODES):
    url = f"{ERDDAP}/tabledap/allDatasets.csv?datasetID,title,institution"
    data = pd.read_csv(url, comment="#", dtype=str)
    data.columns = [c.strip().lower() for c in data.columns]
    data = data[data["title"].str.contains("radial", case=False, na=False)].copy()
    prefixes_by_site = {"FIT": ("FIT",), "FAU": ("FAU",), "UM": ("UM", "UMiami"), "USF": ("USF",)}
    prefixes = sorted({prefix for code in site_codes for prefix in prefixes_by_site.get(code.upper(), (code,))})
    prefix_pattern = r"^(?:" + "|".join(prefixes) + r")_"
    data = data[data["datasetid"].str.contains(prefix_pattern, case=False, na=False, regex=True)]
    return data.sort_values(["institution", "datasetid"]).reset_index(drop=True)


def _utc_text(value):
    value = pd.Timestamp(value)
    if value.tzinfo is None:
        value = value.tz_localize("UTC")
    else:
        value = value.tz_convert("UTC")
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_radials(dataset_id, start, end):
    """Download a UTC interval from ERDDAP tableDAP as a dataframe."""
    fields = ["time", "station", "institution", "longitude", "latitude", "antenna_lon", "antenna_lat",
              "VELU", "VELV", "VELO", "BEAR", "HEAD", "RNGE", "SPRC", "VFLG"]
    query = ",".join(fields) + f"&time>={_utc_text(start)}&time<={_utc_text(end)}"
    url = f"{ERDDAP}/tabledap/{quote(dataset_id, safe='')}.csv?{quote(query, safe=',&>=:-TZ') }"
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=(15, 180))
    if response.status_code == 404:
        message = response.text.lower()
        no_matching_rows = "no matching results" in message or (
            "actual_range" in message and "outside" in message
        )
        if no_matching_rows:
            return pd.DataFrame()
    response.raise_for_status()
    from io import StringIO
    # ERDDAP .csv inserts a units row below the column names.
    frame = pd.read_csv(StringIO(response.text), comment="#", skiprows=[1])
    if frame.empty:
        return frame
    frame.columns = [c.strip() for c in frame.columns]
    raw_time = frame["time"].copy()
    for column in ("longitude", "latitude", "antenna_lon", "antenna_lat", "VELU", "VELV", "VELO", "BEAR", "HEAD", "RNGE", "SPRC", "VFLG"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if pd.api.types.is_numeric_dtype(raw_time):
        frame["time_utc"] = pd.to_datetime(raw_time, unit="s", utc=True, errors="coerce")
    else:
        frame["time_utc"] = pd.to_datetime(raw_time, utc=True, errors="coerce")
    if "station" in frame:
        frame["site"] = frame["station"].fillna(dataset_id.split("_")[-1]).astype(str)
    else:
        frame["site"] = dataset_id.split("_")[-1]
    frame["dataset_id"] = dataset_id
    frame["LOND"] = frame["longitude"]
    frame["LATD"] = frame["latitude"]
    # The radials use U/V components for the same arrow direction as HFRadarPy plot_ruv.
    if "VELU" in frame and "VELV" in frame:
        frame["speed_uv"] = np.hypot(frame.VELU, frame.VELV)
        frame["bearing_uv"] = (np.degrees(np.arctan2(frame.VELU, frame.VELV)) + 360) % 360
    return frame.dropna(subset=["time_utc", "LOND", "LATD"]).reset_index(drop=True)


def discover_sweep_times(dataset_id, start, end):
    """Return distinct UTC sweep timestamps without downloading the radial rows."""
    from io import StringIO

    query = f"time&time>={_utc_text(start)}&time<{_utc_text(end)}&distinct()"
    url = f"{ERDDAP}/tabledap/{quote(dataset_id, safe='')}.csv?{quote(query, safe=',&>=:-TZ()<>()')}"
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=(15, 180))
    response.raise_for_status()
    frame = pd.read_csv(StringIO(response.text), comment="#", skiprows=[1])
    if frame.empty or "time" not in frame:
        return []
    raw = frame["time"]
    if pd.api.types.is_numeric_dtype(raw):
        times = pd.to_datetime(raw, unit="s", utc=True, errors="coerce")
    else:
        times = pd.to_datetime(raw, utc=True, errors="coerce")
    return sorted(times.dropna().drop_duplicates().tolist())


def _primary(*columns):
    """HFRadarPy primary flag: worst evaluated flag; Not Evaluated is ignored."""
    values = np.column_stack(columns).astype(int)
    evaluated = np.where(values == 2, 1, values)
    return evaluated.max(axis=1)


def _radial_q205_hfr_flags(sweep, velocity, angular_resolution, range_cell_limit, angular_limit, current_difference):
    """Port HFRadarPy's spatial-median bin-window logic for ERDDAP radial rows."""
    n = len(sweep)
    flags = np.ones(n, dtype=int)
    if not {"RNGE", "BEAR"}.issubset(sweep.columns):
        return np.full(n, 2, dtype=int)
    try:
        ranges = pd.to_numeric(sweep["RNGE"], errors="coerce").to_numpy(float)
        bearings = pd.to_numeric(sweep["BEAR"], errors="coerce").to_numpy(float)
        bearing_step = float(angular_resolution)
        if not np.isfinite(bearing_step) or bearing_step <= 0:
            raise ValueError("invalid radial-header angular resolution")
        range_limit = int(round(float(range_cell_limit)))
        bearing_limit = int(float(angular_limit) / bearing_step)
        if range_limit < 0 or bearing_limit < 0:
            raise ValueError("invalid Q205 neighborhood limits")

        if "SPRC" in sweep.columns and pd.to_numeric(sweep["SPRC"], errors="coerce").notna().any():
            range_cells = pd.to_numeric(sweep["SPRC"], errors="coerce").to_numpy(float)
        else:
            unique_ranges = np.sort(np.unique(ranges[np.isfinite(ranges)]))
            range_steps = pd.Series(unique_ranges).diff().dropna()
            range_steps = range_steps[range_steps > 0]
            if range_steps.empty:
                raise ValueError("range resolution unavailable")
            range_step = float(range_steps.mode().iloc[0])
            range_cells = ranges / range_step
        if not np.all(np.isfinite(range_cells)):
            raise ValueError("range cells contain missing values")

        bearing_adjustment = np.mod(np.nanmin(bearings), bearing_step)
        bearing_cells = (((bearings - bearing_adjustment) / bearing_step) - 1).astype(int)
        range_cells = np.rint(range_cells).astype(int)
        bearing_count = int(round(360.0 / bearing_step))
        range_count = int(np.max(range_cells)) + 1
        if range_count <= 0 or np.any(range_cells < 0):
            raise ValueError("invalid radial cell indices")
        if bearing_count * range_count > 2_000_000:
            raise ValueError("inferred Q205 grid is too large to evaluate safely")

        radial_grid = np.full((bearing_count, range_count), np.nan, dtype=float)
        index_grid = np.full((bearing_count, range_count), -1, dtype=int)
        for row_index, (bearing_cell, range_cell) in enumerate(zip(bearing_cells, range_cells)):
            radial_grid[bearing_cell, range_cell] = velocity[row_index]
            index_grid[bearing_cell, range_cell] = row_index

        # HFRadarPy's loop only produces a result for occupied radial bins.
        # Iterate those bins directly instead of scanning every empty grid cell.
        for bearing_cell, range_cell in np.argwhere(index_grid >= 0):
            bearing_indexes = np.arange(
                bearing_cell - bearing_limit, bearing_cell + bearing_limit + 1
            ) % bearing_count
            range_indexes = np.arange(
                max(0, range_cell - range_limit),
                min(range_count, range_cell + range_limit + 1),
            )
            neighborhood = radial_grid[np.ix_(bearing_indexes, range_indexes)]
            median = np.nanmedian(neighborhood) if np.isfinite(neighborhood).any() else np.nan
            row_index = index_grid[bearing_cell, range_cell]
            if np.isfinite(median):
                difference = abs(velocity[row_index] - median)
                if difference > float(current_difference):
                    flags[row_index] = 4
        return flags
    except Exception:
        # HFRadarPy marks the test Not Evaluated when its spatial test cannot run.
        return np.full(n, 2, dtype=int)


def _radial_q205_kdtree_flags(sweep, velocity, range_cell_limit, angular_limit,
                       neighborhood_radius, min_neighbors, current_difference):
    """KD-tree spatial-median approximation for ERDDAP rows without radial headers."""
    n = len(sweep)
    flags = np.ones(n, dtype=int)
    if not {"RNGE", "BEAR"}.issubset(sweep.columns):
        return np.full(n, 2, dtype=int)
    ranges = pd.to_numeric(sweep["RNGE"], errors="coerce").to_numpy(float)
    bearings = pd.to_numeric(sweep["BEAR"], errors="coerce").to_numpy(float)
    valid = np.isfinite(ranges) & np.isfinite(bearings) & np.isfinite(velocity)
    if valid.sum() < int(min_neighbors):
        return flags

    local_ranges = ranges[valid]
    range_diffs = np.diff(np.unique(np.sort(local_ranges)))
    range_diffs = range_diffs[range_diffs > 0.01]
    range_step = float(np.median(range_diffs)) if len(range_diffs) else 3.0
    range_scale = max(float(range_cell_limit) * range_step, 0.1)
    angle_width = max(float(angular_limit), 0.1)
    angles = bearings[valid] % 360.0
    values = velocity[valid]
    coords = np.column_stack((local_ranges / range_scale, angles / angle_width))
    angle_wrap = 360.0 / angle_width
    wrapped = np.vstack((coords + [0, -angle_wrap], coords, coords + [0, angle_wrap]))
    tree = cKDTree(wrapped)

    valid_rows = np.flatnonzero(valid)
    for local_index, point in enumerate(coords):
        candidates = tree.query_ball_point(point, float(neighborhood_radius))
        original = np.unique(np.asarray(candidates, dtype=int) % len(coords))
        local = values[original]
        if len(local) >= int(min_neighbors) and abs(values[local_index] - np.median(local)) > float(current_difference):
            flags[valid_rows[local_index]] = 4
    return flags


def _get_angular_resolution(frame):
    """Read radial-header angular resolution when a caller has attached it."""
    raw = frame.attrs.get("AngularResolution", frame.attrs.get("angular_resolution"))
    if raw is None and isinstance(frame.attrs.get("metadata"), dict):
        metadata = frame.attrs["metadata"]
        raw = metadata.get("AngularResolution", metadata.get("angular_resolution"))
    if raw is None and "AngularResolution" in frame.columns:
        values = pd.to_numeric(frame["AngularResolution"], errors="coerce").dropna()
        raw = values.iloc[0] if not values.empty else None
    if raw is None:
        return None
    if isinstance(raw, str):
        import re
        match = re.search(r"[-+]?\d*\.?\d+", raw)
        if not match:
            return None
        raw = match.group(0)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) and value > 0 else None


def _radial_q205_flags(sweep, velocity, angular_resolution, range_cell_limit,
                       angular_limit, neighborhood_radius, min_neighbors, current_difference):
    """Use HFRadarPy binning when header metadata exists; otherwise use KD-tree fallback."""
    if angular_resolution is not None:
        return _radial_q205_hfr_flags(
            sweep, velocity, angular_resolution, range_cell_limit, angular_limit, current_difference
        )
    return _radial_q205_kdtree_flags(
        sweep, velocity, range_cell_limit, angular_limit,
        neighborhood_radius, min_neighbors, current_difference
    )


def evaluate_radial_qc(frame, previous=None, max_speed=250, high_speed=150,
                       spatial_difference=30, temporal_warn=36, temporal_fail=54,
                       q203_invalid_mask=128, q205_range_factor=2.1,
                       q205_bearing_width=10, q205_neighborhood_radius=1.0,
                       q205_min_neighbors=3, temporal_max_gap_minutes=None,
                       q206_nearest_neighbor=False):
    """Evaluate available radial QC using HFRadarPy behavior where ERDDAP fields permit."""
    out = frame.copy().reset_index(drop=True)
    radial_velocity = pd.to_numeric(out.get("VELO", out.get("speed_uv")), errors="coerce").to_numpy(float)
    speed = np.abs(radial_velocity)
    # HFRadarPy initializes Q202 to Pass and applies strict greater-than thresholds.
    q202 = np.where(speed > max_speed, 4, np.where(speed > high_speed, 3, 1))

    if "VFLG" in out:
        vflg = pd.to_numeric(out["VFLG"], errors="coerce")
        q203 = np.where(vflg.to_numpy() == int(q203_invalid_mask), 4, 1)
    else:
        q203 = np.full(len(out), 2, dtype=int)

    q205 = np.full(len(out), 2, dtype=int)
    if {"dataset_id", "time_utc"}.issubset(out.columns):
        for _, sweep in out.groupby(["dataset_id", "time_utc"], sort=False):
            ix = sweep.index.to_numpy()
            angular_resolution = _get_angular_resolution(sweep)
            q205[ix] = _radial_q205_flags(
                sweep, radial_velocity[ix], angular_resolution, q205_range_factor, q205_bearing_width,
                q205_neighborhood_radius, q205_min_neighbors, spatial_difference
            )
    elif len(out):
        angular_resolution = _get_angular_resolution(out)
        q205[:] = _radial_q205_flags(
            out, radial_velocity, angular_resolution, q205_range_factor, q205_bearing_width,
            q205_neighborhood_radius, q205_min_neighbors, spatial_difference
        )

    # HFRadarPy compares exact LOND/LATD coordinates against the specified
    # preceding file. Missing coordinates in that file remain Not Evaluated.
    q206 = np.full(len(out), 2, dtype=int)
    history = previous.copy() if previous is not None and not previous.empty else pd.DataFrame()
    if {"LOND", "LATD", "time_utc"}.issubset(out.columns):
        group_columns = [c for c in ("dataset_id", "time_utc") if c in out]
        for _, sweep in out.groupby(group_columns, sort=False):
            sweep_time = pd.Timestamp(sweep["time_utc"].iloc[0])
            candidates = []
            if not history.empty:
                older = history[pd.to_datetime(history["time_utc"], utc=True) < sweep_time].copy()
                if "dataset_id" in sweep and "dataset_id" in older:
                    older = older[older["dataset_id"] == sweep["dataset_id"].iloc[0]]
                candidates.append(older)
            earlier = out[pd.to_datetime(out["time_utc"], utc=True) < sweep_time].copy()
            if "dataset_id" in sweep and "dataset_id" in earlier:
                earlier = earlier[earlier["dataset_id"] == sweep["dataset_id"].iloc[0]]
            candidates.append(earlier)
            candidates = [part for part in candidates if not part.empty]
            if not candidates:
                continue
            prior = pd.concat(candidates, ignore_index=True)
            prior_time = pd.to_datetime(prior["time_utc"], utc=True).max()
            prior = prior[pd.to_datetime(prior["time_utc"], utc=True) == prior_time]
            if temporal_max_gap_minutes is not None and (sweep_time - prior_time).total_seconds() > float(temporal_max_gap_minutes) * 60:
                continue
            if "site" in sweep and "site" in prior:
                prior = prior[prior["site"] == sweep["site"].iloc[0]]
            old_velocity_column = "VELO" if "VELO" in prior else ("speed_uv" if "speed_uv" in prior else None)
            if old_velocity_column is None:
                continue
            if q206_nearest_neighbor and {"RNGE", "BEAR"}.issubset(sweep.columns) and {"RNGE", "BEAR"}.issubset(prior.columns):
                old = prior[["RNGE", "BEAR", old_velocity_column]].copy()
                old[["RNGE", "BEAR", old_velocity_column]] = old[["RNGE", "BEAR", old_velocity_column]].apply(pd.to_numeric, errors="coerce")
                old = old.dropna(subset=["RNGE", "BEAR", old_velocity_column]).reset_index(drop=True)
                current = sweep[["RNGE", "BEAR"]].apply(pd.to_numeric, errors="coerce")
                current_ix = sweep.index.to_numpy()[np.isfinite(current.to_numpy(float)).all(axis=1)]
                current_coords = current.loc[np.isfinite(current.to_numpy(float)).all(axis=1)].to_numpy(float)
                if old.empty or not len(current_ix):
                    continue
                old_coords = old[["RNGE", "BEAR"]].to_numpy(float)
                # Wrap bearing at 0/360 while retaining notebook-style unbounded nearest matching.
                wrapped = np.vstack((old_coords + [0, -360], old_coords, old_coords + [0, 360]))
                tree = cKDTree(wrapped)
                _, nearest = tree.query(current_coords, k=1)
                old_ix = np.asarray(nearest, dtype=int) % len(old_coords)
                old_velocity = old.iloc[old_ix][old_velocity_column].to_numpy(float)
            else:
                old = prior[["LOND", "LATD", old_velocity_column]].drop_duplicates(["LOND", "LATD"], keep="last")
                old = old.rename(columns={old_velocity_column: "_previous_velocity"})
                current = sweep[["LOND", "LATD"]].copy()
                current["_row_index"] = sweep.index
                matched = current.merge(old, on=["LOND", "LATD"], how="left", sort=False)
                current_ix = matched["_row_index"].to_numpy(dtype=int)
                old_velocity = pd.to_numeric(matched["_previous_velocity"], errors="coerce").to_numpy(float)
            delta = np.abs(radial_velocity[current_ix] - old_velocity)
            available = np.isfinite(old_velocity)
            # Match HFRadarPy's strict comparisons, including its boundary behavior.
            local = np.ones(len(current_ix), dtype=int)
            local[available & (delta > float(temporal_fail))] = 4
            local[available & (delta < float(temporal_fail)) & (delta > float(temporal_warn))] = 3
            q206[current_ix[available]] = local[available]
    out["Q201"] = 2  # Source LLUV headers are unavailable in ERDDAP tableDAP.
    out["Q202"], out["Q203"], out["Q205"], out["Q206"] = q202, q203, q205, q206
    out["PRIM"] = _primary(q202, q203, q205, q206)
    return out


def plot_radial_qc_arrows(frame, qc_column="PRIM", scale_minutes=12,
                          color_override=None, layer_name=None, line_width=2,
                          time_window=None):
    """Plot radial velocity arrows whose geodesic length scales with speed and time."""
    from plotly.graph_objects import Figure, Scattermap
    from pyproj import Geod

    colors = {"Pass": "#2ca25f", "Not evaluated": "#969696", "Suspect": "#f0ad00", "Fail": "#d73027"}
    labels = {1: "Pass", 2: "Not evaluated", 3: "Suspect", 4: "Fail"}
    data = frame.copy()
    if data.empty:
        return Figure()
    for column in ("LOND", "LATD", "VELU", "VELV") + ((qc_column,) if qc_column else ()):
        if column not in data:
            raise ValueError(f"Cannot plot arrows: missing required column {column!r}")
    if qc_column:
        data["_qc_label"] = data[qc_column].map(labels).fillna("Not evaluated")
    else:
        data["_qc_label"] = layer_name or "Vectors"
        colors = {data["_qc_label"].iloc[0]: color_override or "#111111"}
    u = pd.to_numeric(data["VELU"], errors="coerce").to_numpy(float)
    v = pd.to_numeric(data["VELV"], errors="coerce").to_numpy(float)
    speed = np.hypot(u, v)
    bearing = (np.degrees(np.arctan2(u, v)) + 360.0) % 360.0
    lon = pd.to_numeric(data["LOND"], errors="coerce").to_numpy(float)
    lat = pd.to_numeric(data["LATD"], errors="coerce").to_numpy(float)
    distance = speed * 0.01 * float(scale_minutes) * 60.0
    valid = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(bearing) & np.isfinite(distance) & (distance > 0.1)
    data = data.loc[valid].reset_index(drop=True)
    u, v, speed, bearing, lon, lat, distance = (arr[valid] for arr in (u, v, speed, bearing, lon, lat, distance))
    geod = Geod(ellps="WGS84")
    end_lon, end_lat, _ = geod.fwd(lon, lat, bearing, distance)
    head_length = distance * 0.25
    left_lon, left_lat, _ = geod.fwd(end_lon, end_lat, bearing + 150.0, head_length)
    right_lon, right_lat, _ = geod.fwd(end_lon, end_lat, bearing - 150.0, head_length)

    fig = Figure()
    for label, color in colors.items():
        indexes = np.flatnonzero(data["_qc_label"].to_numpy() == label)
        if not len(indexes):
            continue
        lons, lats, hover = [], [], []
        for i in indexes:
            row = data.iloc[i]
            time_text = str(row.get("time_utc", ""))
            site_text = str(row.get("site", ""))
            details = [f"{site_text} · {time_text}", f"QC: {label}", f"Speed: {speed[i]:.1f} cm/s", f"Direction: {bearing[i]:.1f}°"]
            impact_status = row.get("_IMPACT_STATUS")
            if pd.notna(impact_status):
                details.append(f"Effect of excluding PRIMARY-fail radials: original vector {str(impact_status).lower()}")
            fail_count = row.get("_PRIMARY_FAIL_COUNT")
            if pd.notna(fail_count) and int(fail_count) > 0:
                details.append(f"PRIMARY-fail radial contributors excluded: {int(fail_count)}")
            for key in ("RNGE", "BEAR", "Q202", "Q203", "Q205", "Q206", "PRIM", "HDOP", "NRAD", "NSITE"):
                if key in row and pd.notna(row[key]):
                    value = labels.get(int(row[key]), "Not evaluated") if key in ("Q202", "Q203", "Q205", "Q206", "PRIM") else row[key]
                    details.append(f"{key}: {value}")
            tip = "<br>".join(details)
            lons.extend([lon[i], end_lon[i], None, end_lon[i], left_lon[i], None, end_lon[i], right_lon[i], None])
            lats.extend([lat[i], end_lat[i], None, end_lat[i], left_lat[i], None, end_lat[i], right_lat[i], None])
            hover.extend([tip, tip, None, tip, tip, None, tip, tip, None])
        fig.add_trace(Scattermap(
            lon=lons, lat=lats, mode="lines", name=label,
            line={"color": color, "width": float(line_width)}, customdata=hover,
            hovertemplate="%{customdata}<extra></extra>", connectgaps=False,
        ))

    if len(data):
        center = {"lat": float(np.nanmean(lat)), "lon": float(np.nanmean(lon))}
    else:
        center = {"lat": 27.5, "lon": -82.0}
    stamp = pd.Timestamp(data.time_utc.iloc[0]).strftime("%Y-%m-%d %H:%M UTC") if "time_utc" in data and len(data) else ""
    title_suffix = time_window if time_window is not None else stamp
    fig.update_layout(
        title=f"{qc_column} QC arrows" + (f" · {title_suffix}" if title_suffix else ""), height=680,
        map={"style": "open-street-map", "center": center, "zoom": 6},
        margin={"l": 0, "r": 0, "t": 50, "b": 0},
        legend={"title": {"text": "QC result"}},
    )
    return fig


def combine_uwls(radials, spacing_km=3, search_radius_km=3, min_radials=3, max_hdop=999, min_sites=2, max_radial_speed=300, max_total_speed=300, track_primary_failures=False):
    """Windowed UWLS vectors using HFRadarPy's solver or its equivalent least-squares equations."""
    try:
        from hfradarpy.hfrnet import uwlsTotal
        solver_name = "HFRadarPy hfrnet.uwlsTotal"
    except (ImportError, ModuleNotFoundError):
        # HFRadarPy 1.0.0.1 does not ship hfradarpy.hfrnet. Its UWLS core
        # routine is a standard unweighted least-squares solution; keep the
        # notebook usable with that package by applying the same equations.
        from types import SimpleNamespace

        def uwlsTotal(rSpeed, rHeading):
            theta = np.deg2rad(np.asarray(rHeading, dtype=float))
            design = np.column_stack((np.cos(theta), np.sin(theta)))
            normal = design.T @ design
            if abs(np.linalg.det(normal)) < 1e-5:
                return SimpleNamespace(u=np.nan, v=np.nan, hdop=np.nan)
            covariance = np.linalg.inv(normal)
            solution = covariance @ design.T @ np.asarray(rSpeed, dtype=float)
            return SimpleNamespace(
                u=solution[0], v=solution[1],
                hdop=np.sqrt(covariance[0, 0] + covariance[1, 1]),
            )

        solver_name = "NumPy UWLS fallback (same equations as HFRadarPy uwlsTotal)"
    from pyproj import Transformer
    frames = [d.copy() for d in radials if d is not None and not d.empty]
    if len(frames) < 2:
        return pd.DataFrame()
    data = pd.concat(frames, ignore_index=True).dropna(subset=["LOND", "LATD", "VELU", "VELV", "site"]).reset_index(drop=True)
    radial_speed = np.hypot(
        pd.to_numeric(data.VELU, errors="coerce").to_numpy(float),
        pd.to_numeric(data.VELV, errors="coerce").to_numpy(float),
    )
    data = data.loc[radial_speed <= float(max_radial_speed)].reset_index(drop=True)
    if data.empty:
        return pd.DataFrame()
    # Seed grid only in actual overlapping radial coverage: bins with at least two sites within search radius.
    transform = Transformer.from_crs("EPSG:4326", "EPSG:32617", always_xy=True)
    x, y = transform.transform(data.LOND.to_numpy(), data.LATD.to_numpy())
    data["_x"], data["_y"] = x, y
    xy = data[["_x", "_y"]].to_numpy()
    cell = max(float(spacing_km)*1000, 1000)
    keys = np.round(xy/cell).astype(int)
    candidates = pd.DataFrame({"ix": keys[:,0], "iy": keys[:,1], "x": xy[:,0], "y": xy[:,1], "lon": data.LOND, "lat": data.LATD}).groupby(["ix","iy"]).agg(x=("x","mean"), y=("y","mean"), lon=("lon","mean"), lat=("lat","mean"))
    grid = candidates[["x","y"]].to_numpy()
    if not len(grid):
        return pd.DataFrame()
    tree = cKDTree(xy)
    results = []
    radius = float(search_radius_km)*1000
    for i, (gx, gy) in enumerate(grid):
        idx = tree.query_ball_point([gx,gy], radius)
        obs = data.iloc[idx]
        site_count = obs.dataset_id.nunique() if "dataset_id" in obs else obs.site.nunique()
        if site_count < int(min_sites) or len(obs) < int(min_radials):
            continue
        speed = np.hypot(obs.VELU.to_numpy(float), obs.VELV.to_numpy(float))
        compass = (np.degrees(np.arctan2(obs.VELU.to_numpy(float), obs.VELV.to_numpy(float)))+360)%360
        heading = (90-compass)%360
        sol = uwlsTotal(speed, heading)
        total_speed = float(np.hypot(sol.u, sol.v)) if np.isfinite(sol.u) and np.isfinite(sol.v) else np.nan
        if not np.isfinite(total_speed) or not np.isfinite(sol.hdop) or sol.hdop > max_hdop or total_speed > float(max_total_speed):
            continue
        result_row = {"LOND": candidates.iloc[i].lon, "LATD": candidates.iloc[i].lat,
                      "VELU": float(sol.u), "VELV": float(sol.v), "VELO": total_speed,
                      "HDOP": float(sol.hdop), "NRAD": len(obs), "NSITE": site_count}
        if track_primary_failures:
            cell_key = candidates.index[i]
            result_row["_GRID_X"], result_row["_GRID_Y"] = int(cell_key[0]), int(cell_key[1])
            result_row["_PRIMARY_FAIL_COUNT"] = int((obs["PRIM"] == 4).sum()) if "PRIM" in obs else 0
        results.append(result_row)
    result = pd.DataFrame(results)
    result.attrs["solver"] = solver_name
    return result


def crossing_angle_points(radials, proximity_km=5):
    """Return nearby pairwise radial-axis crossing angles for selected datasets."""
    from itertools import combinations
    from pyproj import Transformer

    frames = [frame.copy() for frame in radials if frame is not None and not frame.empty]
    if len(frames) < 2:
        return pd.DataFrame(columns=["lon", "lat", "angle", "dataset_a", "dataset_b"])
    data = pd.concat(frames, ignore_index=True)
    if not {"dataset_id", "LOND", "LATD", "bearing_uv"}.issubset(data.columns):
        return pd.DataFrame(columns=["lon", "lat", "angle", "dataset_a", "dataset_b"])
    transform = Transformer.from_crs("EPSG:4326", "EPSG:32617", always_xy=True)
    rows = []
    for dataset_a, dataset_b in combinations(data.dataset_id.dropna().unique(), 2):
        a = data[data.dataset_id == dataset_a].drop_duplicates(["LOND", "LATD"]).dropna(subset=["LOND", "LATD", "bearing_uv"])
        b = data[data.dataset_id == dataset_b].drop_duplicates(["LOND", "LATD"]).dropna(subset=["LOND", "LATD", "bearing_uv"])
        if a.empty or b.empty:
            continue
        ax, ay = transform.transform(a.LOND.to_numpy(), a.LATD.to_numpy())
        bx, by = transform.transform(b.LOND.to_numpy(), b.LATD.to_numpy())
        distances, nearest = cKDTree(np.column_stack((bx, by))).query(
            np.column_stack((ax, ay)), distance_upper_bound=float(proximity_km) * 1000
        )
        for index in np.flatnonzero(np.isfinite(distances)):
            angle = abs((float(a.iloc[index].bearing_uv) - float(b.iloc[int(nearest[index])].bearing_uv) + 90) % 180 - 90)
            rows.append((a.iloc[index].LOND, a.iloc[index].LATD, angle, dataset_a, dataset_b))
    return pd.DataFrame(rows, columns=["lon", "lat", "angle", "dataset_a", "dataset_b"])


