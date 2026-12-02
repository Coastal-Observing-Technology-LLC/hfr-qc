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
    values = np.column_stack(columns).astype(int)
    # QARTOD primary flag: fail dominates suspect; then not evaluated; else pass.
    return np.where(np.any(values == 4, axis=1), 4,
           np.where(np.any(values == 3, axis=1), 3,
           np.where(np.all(values == 2, axis=1), 2, 1)))


def evaluate_radial_qc(frame, previous=None, max_speed=250, high_speed=150,
                       spatial_difference=30, temporal_warn=36, temporal_fail=54,
                       q203_invalid_mask=128, q205_range_factor=2.1,
                       q205_bearing_width=10, q205_neighborhood_radius=1.0,
                       q205_min_neighbors=3,
                       temporal_max_gap_minutes=90):
    """Evaluate Q202, Q203, Q205, Q206 on ERDDAP rows; Q201 is unavailable for tabular exports."""
    out = frame.copy().reset_index(drop=True)
    radial_velocity = pd.to_numeric(out.get("VELO", out.get("speed_uv")), errors="coerce").to_numpy()
    speed = np.abs(radial_velocity)
    q202 = np.where(speed > max_speed, 4, np.where(speed > high_speed, 3, 1))
    if "VFLG" in out:
        q203 = np.where((pd.to_numeric(out.VFLG, errors="coerce").fillna(0).astype(int).to_numpy() & int(q203_invalid_mask)) != 0, 4, 1)
    else:
        q203 = np.full(len(out), 2)

    q205 = np.ones(len(out), dtype=int)
    # Approximate the radial spatial median separately for each dataset sweep.
    if {"RNGE", "BEAR"}.issubset(out.columns) and out["RNGE"].notna().any():
        for _, sweep in out.groupby(["dataset_id", "time_utc"], sort=False):
            ix = sweep.index.to_numpy()
            rng = pd.to_numeric(sweep.RNGE, errors="coerce").to_numpy(float)
            bearing = pd.to_numeric(sweep.BEAR, errors="coerce").to_numpy(float)
            valid = np.isfinite(rng) & np.isfinite(bearing) & np.isfinite(radial_velocity[ix])
            if valid.sum() < int(q205_min_neighbors):
                continue
            local_range = rng[valid]
            range_diffs = np.diff(np.unique(np.sort(local_range)))
            range_diffs = range_diffs[range_diffs > 0.01]
            range_step = float(np.median(range_diffs)) if len(range_diffs) else 3.0
            # Scale angular distance to a 10 degree neighborhood and wrap 0/360.
            rscale = max(float(q205_range_factor) * range_step, 0.1)
            angles = bearing[valid] % 360.0
            ranges = rng[valid]
            values = radial_velocity[ix][valid]
            angle_width = max(float(q205_bearing_width), 0.1)
            coords = np.column_stack((ranges / rscale, angles / angle_width))
            angle_wrap = 360.0 / angle_width
            wrapped = np.vstack((coords + [0, -angle_wrap], coords, coords + [0, angle_wrap]))
            tree = cKDTree(wrapped)
            for j, point in enumerate(coords):
                neighbors = tree.query_ball_point(point, float(q205_neighborhood_radius))
                # Replicated wrap points represent the same original observation; deduplicate them.
                original = np.unique(np.asarray(neighbors) % len(coords))
                local = values[original]
                if len(local) >= int(q205_min_neighbors) and abs(values[j] - np.median(local)) > spatial_difference:
                    q205[ix[np.flatnonzero(valid)[j]]] = 4
    else:
        q205[:] = 2

    q206 = np.full(len(out), 2, dtype=int)
    history = previous.copy() if previous is not None and not previous.empty else pd.DataFrame()
    if {"RNGE", "BEAR", "time_utc"}.issubset(out.columns):
        group_columns = [c for c in ("dataset_id", "time_utc") if c in out]
        if "time_utc" not in group_columns:
            group_columns.append("time_utc")
        for _, sweep in out.groupby(group_columns, sort=False):
            sweep_time = pd.Timestamp(sweep["time_utc"].iloc[0])
            current_indexes = sweep.index.to_numpy()
            if not history.empty:
                older = history[history.time_utc < sweep_time].copy()
            else:
                older = pd.DataFrame()
            earlier_current = out[out.time_utc < sweep_time]
            if "dataset_id" in out:
                dataset_id = sweep["dataset_id"].iloc[0]
                older = older[older.dataset_id == dataset_id] if "dataset_id" in older else older
                earlier_current = earlier_current[earlier_current.dataset_id == dataset_id]
            candidate_frames = [frame for frame in (older, earlier_current) if not frame.empty]
            if not candidate_frames:
                continue
            candidates = pd.concat(candidate_frames, ignore_index=True)
            if "site" in out and "site" in candidates:
                candidates = candidates[candidates.site == sweep.site.iloc[0]]
            if candidates.empty:
                continue
            prior_time = pd.to_datetime(candidates.time_utc, utc=True).max()
            if (sweep_time - prior_time).total_seconds() > float(temporal_max_gap_minutes) * 60:
                continue
            old = candidates[pd.to_datetime(candidates.time_utc, utc=True) == prior_time].dropna(subset=["RNGE", "BEAR"])
            current = sweep.dropna(subset=["RNGE", "BEAR"])
            if old.empty or current.empty:
                continue
            # Match the same radial bin in both files. Unmatched coverage remains not evaluated.
            current_rows = sweep.copy()
            old_rows = old.copy()
            current_rows["_current_index"] = current_rows.index
            current_rows["_range_key"] = pd.to_numeric(current_rows["RNGE"], errors="coerce").round(4)
            old_rows["_range_key"] = pd.to_numeric(old_rows["RNGE"], errors="coerce").round(4)
            current_rows["_bearing_key"] = (pd.to_numeric(current_rows["BEAR"], errors="coerce") % 360.0).round(4)
            old_rows["_bearing_key"] = (pd.to_numeric(old_rows["BEAR"], errors="coerce") % 360.0).round(4)
            match_keys = ["_range_key", "_bearing_key"]
            if "site" in current_rows and "site" in old_rows:
                match_keys.insert(0, "site")
            old_velocity_column = next((column for column in ("VELO", "speed_uv") if column in old_rows), None)
            if old_velocity_column is None:
                continue
            old_rows["_previous_velocity"] = pd.to_numeric(old_rows[old_velocity_column], errors="coerce")
            old_rows = old_rows.dropna(subset=match_keys + ["_previous_velocity"]).drop_duplicates(match_keys, keep="last")
            current_rows = current_rows.dropna(subset=match_keys)
            matched = current_rows.merge(old_rows[match_keys + ["_previous_velocity"]], on=match_keys, how="inner", sort=False)
            if matched.empty:
                continue
            current_ix = matched["_current_index"].to_numpy(dtype=int)
            old_velocity = matched["_previous_velocity"].to_numpy(dtype=float)
            delta = np.abs(radial_velocity[current_ix] - old_velocity)
            q206[current_ix] = np.where(delta >= temporal_fail, 4, np.where(delta >= temporal_warn, 3, 1))
    out["Q201"] = 2  # The original LLUV file syntax cannot be validated from tabular ERDDAP rows.
    out["Q202"], out["Q203"], out["Q205"], out["Q206"] = q202, q203, q205, q206
    out["PRIM"] = _primary(q202, q203, q205, q206)
    return out


def plot_radial_qc_arrows(frame, qc_column="PRIM", scale_minutes=12,
                          color_override=None, layer_name=None):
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
            for key in ("RNGE", "BEAR", "Q202", "Q203", "Q205", "Q206", "PRIM", "HDOP", "NRAD", "NSITE"):
                if key in row and pd.notna(row[key]):
                    details.append(f"{key}: {row[key]}")
            tip = "<br>".join(details)
            lons.extend([lon[i], end_lon[i], None, end_lon[i], left_lon[i], None, end_lon[i], right_lon[i], None])
            lats.extend([lat[i], end_lat[i], None, end_lat[i], left_lat[i], None, end_lat[i], right_lat[i], None])
            hover.extend([tip, tip, None, tip, tip, None, tip, tip, None])
        fig.add_trace(Scattermap(
            lon=lons, lat=lats, mode="lines", name=label,
            line={"color": color, "width": 2}, customdata=hover,
            hovertemplate="%{customdata}<extra></extra>", connectgaps=False,
        ))

    if len(data):
        center = {"lat": float(np.nanmean(lat)), "lon": float(np.nanmean(lon))}
    else:
        center = {"lat": 27.5, "lon": -82.0}
    stamp = pd.Timestamp(data.time_utc.iloc[0]).strftime("%Y-%m-%d %H:%M UTC") if "time_utc" in data and len(data) else ""
    fig.update_layout(
        title=f"{qc_column} QC arrows · {stamp}", height=680,
        map={"style": "open-street-map", "center": center, "zoom": 6},
        margin={"l": 0, "r": 0, "t": 50, "b": 0},
        legend={"title": {"text": "QC result"}},
    )
    return fig


def combine_uwls(radials, spacing_km=3, search_radius_km=3, min_radials=3, max_hdop=999, min_sites=2, max_radial_speed=300, max_total_speed=300):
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
        results.append({"LOND": candidates.iloc[i].lon, "LATD": candidates.iloc[i].lat,
                        "VELU": float(sol.u), "VELV": float(sol.v), "VELO": total_speed,
                        "HDOP": float(sol.hdop), "NRAD": len(obs), "NSITE": site_count})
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


