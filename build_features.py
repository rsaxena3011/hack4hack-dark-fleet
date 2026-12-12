"""Dark Fleet, Round 2: per-ship feature builder.

Reads one *_pings.parquet + side tables, writes per-ship aggregate features
to round2/cache/features_<split>.csv. Same code path for train and test.
Memory-bounded: aggregates per ship with groupby; sampled pings only for
port/zone geometry. No paired-ship meeting features (baseline scope).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # c157-hack4hack-ml-challenge/
DATA = os.path.join(ROOT, "data_round2")
CACHE = os.path.join(HERE, "cache")
os.makedirs(CACHE, exist_ok=True)

EARTH_R = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2.0) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def circ_diff_deg(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def point_in_polygon_np(px, py, vx, vy):
    """Ray casting, vectorised. px,py: (n,) points; vx,vy: (m,) polygon verts."""
    inside = np.zeros(len(px), dtype=bool)
    n = len(vx)
    for i in range(n):
        x1, y1 = vx[i], vy[i]
        x2, y2 = vx[(i + 1) % n], vy[(i + 1) % n]
        cond = ((y1 > py) != (y2 > py)) & (
            px < (x2 - x1) * (py - y1) / (y2 - y1 + 1e-12) + x1
        )
        inside ^= cond
    return inside


def build_ping_features(pings):
    """Per-ship aggregates from the ping table. pings sorted by ship_id, ts."""
    pings = pings.sort_values(["ship_id", "ts"]).reset_index(drop=True)
    g = pings.groupby("ship_id", sort=True)

    ship_ids = g.size().index
    feats = pd.DataFrame({"ship_id": ship_ids})

    # --- time / gaps ---
    ts_min = g["ts"].min()
    ts_max = g["ts"].max()
    feats["n_pings"] = g.size().values
    feats["duration_h"] = (ts_max - ts_min).values / 3600.0
    feats["track_start"] = ts_min.values
    feats["track_end"] = ts_max.values

    dt = pings.groupby("ship_id")["ts"].diff()
    pings["_dt"] = dt
    dtg = pings.groupby("ship_id")["_dt"]
    feats["gap_median_s"] = dtg.median().values
    feats["gap_p90_s"] = dtg.quantile(0.9).values
    feats["gap_max_s"] = dtg.max().values
    feats["gap_mean_s"] = dtg.mean().values
    feats["n_gap_1h"] = (pings["_dt"] > 3600).groupby(pings["ship_id"]).sum().values
    feats["n_gap_6h"] = (pings["_dt"] > 21600).groupby(pings["ship_id"]).sum().values
    feats["n_gap_24h"] = (pings["_dt"] > 86400).groupby(pings["ship_id"]).sum().values
    feats["frac_gap_1h"] = feats["n_gap_1h"] / np.maximum(feats["n_pings"] - 1, 1)

    # duplicate timestamps (statement warns of dupes)
    feats["n_dup_ts"] = (
        pings.duplicated(subset=["ship_id", "ts"]).groupby(pings["ship_id"]).sum().values
    )

    # --- speed ---
    sog = pings["sog"]
    sg = sog.groupby(pings["ship_id"])
    feats["sog_mean"] = sg.mean().values
    feats["sog_std"] = sg.std().values
    feats["sog_median"] = sg.median().values
    feats["sog_p10"] = sg.quantile(0.10).values
    feats["sog_p90"] = sg.quantile(0.90).values
    feats["sog_p99"] = sg.quantile(0.99).values
    feats["sog_max"] = sg.max().values
    feats["sog_cv"] = feats["sog_std"] / feats["sog_mean"].replace(0, np.nan)
    feats["frac_sog_0"] = (sog == 0).groupby(pings["ship_id"]).mean().values
    feats["frac_sog_lt05"] = (sog < 0.5).groupby(pings["ship_id"]).mean().values
    feats["frac_sog_05_2"] = ((sog >= 0.5) & (sog < 2)).groupby(pings["ship_id"]).mean().values
    feats["frac_sog_2_5"] = ((sog >= 2) & (sog < 5)).groupby(pings["ship_id"]).mean().values
    feats["frac_sog_5_10"] = ((sog >= 5) & (sog < 10)).groupby(pings["ship_id"]).mean().values
    feats["frac_sog_gt10"] = (sog > 10).groupby(pings["ship_id"]).mean().values
    feats["frac_sog_gt15"] = (sog > 15).groupby(pings["ship_id"]).mean().values

    # --- course / turning ---
    cog = pings["cog"]
    cog_diff = cog.groupby(pings["ship_id"]).diff()
    pings["_cogdiff"] = np.abs(circ_diff_deg(cog_diff.fillna(0).values, 0.0))
    # first ping per ship has no diff; mask it out via _dt NaN
    pings.loc[pings["_dt"].isna(), "_cogdiff"] = np.nan
    cg = pings.groupby("ship_id")["_cogdiff"]
    feats["turn_mean"] = cg.mean().values
    feats["turn_std"] = cg.std().values
    feats["turn_p90"] = cg.quantile(0.90).values
    feats["frac_turn_gt30"] = (pings["_cogdiff"] > 30).groupby(pings["ship_id"]).mean().values
    feats["frac_turn_gt90"] = (pings["_cogdiff"] > 90).groupby(pings["ship_id"]).mean().values

    # heading vs course mismatch (heading 511 = NA)
    hd = pings["heading"].astype(float)
    valid_hd = hd != 511
    mismatch = np.abs(circ_diff_deg(cog.values, hd.values))
    pings["_hdmis"] = np.where(valid_hd, mismatch, np.nan)
    hg = pings.groupby("ship_id")["_hdmis"]
    feats["hdmis_mean"] = hg.mean().values
    feats["frac_hdmis_gt30"] = (pings["_hdmis"] > 30).groupby(pings["ship_id"]).mean().values
    feats["frac_heading_na"] = (~valid_hd).groupby(pings["ship_id"]).mean().values

    # rate of turn (rot -128 = NA)
    rot = pings["rot"].astype(float)
    valid_rot = rot != -128
    pings["_absrot"] = np.where(valid_rot, np.abs(rot), np.nan)
    rg = pings.groupby("ship_id")["_absrot"]
    feats["absrot_mean"] = rg.mean().values
    feats["absrot_p90"] = rg.quantile(0.90).values
    feats["frac_rot_na"] = (~valid_rot).groupby(pings["ship_id"]).mean().values

    # --- nav status fractions ---
    for s in (0, 1, 2, 5, 7, 8, 15):
        feats[f"frac_nav{s}"] = (pings["nav_status"] == s).groupby(pings["ship_id"]).mean().values

    # --- draught / dims ---
    dg = pings.groupby("ship_id")["draught"]
    feats["draught_mean"] = dg.mean().values
    feats["draught_std"] = dg.std().values
    feats["draught_min"] = dg.min().values
    feats["draught_max"] = dg.max().values
    feats["ship_len_m"] = (pings["dim_bow"] + pings["dim_stern"]).groupby(pings["ship_id"]).mean().values

    # --- position / path ---
    lat = pings["lat"].values
    lon = pings["lon"].values
    pings["_lat_prev"] = pings.groupby("ship_id")["lat"].shift(1)
    pings["_lon_prev"] = pings.groupby("ship_id")["lon"].shift(1)
    step = haversine_km(
        pings["_lat_prev"].fillna(pings["lat"]).values,
        pings["_lon_prev"].fillna(pings["lon"]).values,
        lat, lon,
    )
    pings["_step_km"] = np.where(pings["_dt"].isna(), np.nan, step)
    stg = pings.groupby("ship_id")["_step_km"]
    feats["path_km"] = stg.sum(min_count=1).values
    feats["step_median_km"] = stg.median().values
    feats["step_max_km"] = stg.max().values
    feats["step_p99_km"] = stg.quantile(0.99).values
    feats["n_teleport_20km"] = (pings["_step_km"] > 20).groupby(pings["ship_id"]).sum().values
    feats["n_teleport_50km"] = (pings["_step_km"] > 50).groupby(pings["ship_id"]).sum().values
    feats["lat_centroid"] = g["lat"].mean().values
    feats["lon_centroid"] = g["lon"].mean().values
    feats["lat_std"] = g["lat"].std().values
    feats["lon_std"] = g["lon"].std().values
    feats["lat_range"] = (g["lat"].max() - g["lat"].min()).values
    feats["lon_range"] = (g["lon"].max() - g["lon"].min()).values

    # --- shore / night / receiver / misc ---
    dsg = pings.groupby("ship_id")["dist_shore_km"]
    feats["shore_mean"] = dsg.mean().values
    feats["shore_min"] = dsg.min().values
    feats["shore_max"] = dsg.max().values
    feats["shore_p10"] = dsg.quantile(0.10).values
    feats["frac_shore_lt5"] = (pings["dist_shore_km"] < 5).groupby(pings["ship_id"]).mean().values
    feats["frac_shore_gt50"] = (pings["dist_shore_km"] > 50).groupby(pings["ship_id"]).mean().values
    feats["frac_shore_gt100"] = (pings["dist_shore_km"] > 100).groupby(pings["ship_id"]).mean().values
    feats["frac_night"] = pings.groupby("ship_id")["is_night"].mean().values
    feats["frac_recv_sat"] = (pings["receiver"] == "S").groupby(pings["ship_id"]).mean().values
    feats["rssi_mean"] = g["rssi"].mean().values
    feats["rssi_std"] = g["rssi"].std().values
    feats["frac_msg18"] = (pings["msg_type"] == 18).groupby(pings["ship_id"]).mean().values
    feats["frac_classB"] = (pings["ais_class"] == "B").groupby(pings["ship_id"]).mean().values
    feats["wind_mean"] = g["wind_speed"].mean().values
    feats["wave_mean"] = g["wave_height"].mean().values
    feats["current_mean"] = g["current_speed"].mean().values
    feats["depth_mean"] = g["depth_m"].mean().values
    feats["n_dest"] = pings.groupby("ship_id")["destination"].nunique().values
    feats["dest_mode"] = pings.groupby("ship_id")["destination"].agg(
        lambda s: s.mode().iloc[0] if len(s.mode()) else ""
    ).values
    feats["n_firmware"] = pings.groupby("ship_id")["firmware"].nunique().values
    feats["firmware_mode"] = pings.groupby("ship_id")["firmware"].agg(
        lambda s: s.mode().iloc[0] if len(s.mode()) else ""
    ).values
    return feats, pings


def sector_lookup(pings):
    """Assign each ping a sector index (-1 if none) via the 112 lat/lon boxes."""
    sec = pd.read_csv(os.path.join(DATA, "sectors.csv"))
    lat = pings["lat"].values
    lon = pings["lon"].values
    code = np.full(len(pings), -1, dtype=np.int32)
    for i, r in enumerate(sec.itertuples()):
        m = (code == -1) & (lat >= r.lat_min) & (lat < r.lat_max) & (lon >= r.lon_min) & (lon < r.lon_max)
        code[m] = i
    return code, sec


def sampled_pings(pings, per_ship=40):
    """Evenly spaced sample of up to per_ship pings per ship (for geometry)."""
    idx = []
    for _, grp in pings.groupby("ship_id", sort=False):
        n = len(grp)
        if n <= per_ship:
            idx.append(grp.index.values)
        else:
            take = np.linspace(0, n - 1, per_ship).round().astype(int)
            idx.append(grp.index.values[take])
    return pings.loc[np.concatenate(idx)]


def build(split):
    print(f"[{split}] loading pings ...", flush=True)
    pings = pd.read_parquet(os.path.join(DATA, f"{split}_pings.parquet"))
    print(f"[{split}] {len(pings):,} rows, {pings.ship_id.nunique():,} ships", flush=True)

    feats, pings = build_ping_features(pings)
    print(f"[{split}] ping aggregates done: {feats.shape}", flush=True)

    # --- sectors per ping (for licence / fishing features) ---
    code, sec = sector_lookup(pings)
    pings["_sector"] = code
    sec_ids = sec["sector_id"].values
    pings["_sector_id"] = np.where(code >= 0, sec_ids[np.maximum(code, 0)], "")
    fishing = pings["nav_status"] == 7
    fsec = pings[fishing].groupby("ship_id")["_sector_id"]
    fsec_set = fsec.agg(lambda s: set(s[s != ""]))
    feats = feats.set_index("ship_id")
    feats["n_sectors"] = pings.groupby("ship_id")["_sector"].nunique().values
    feats["frac_in_sector"] = (pings["_sector"] >= 0).groupby(pings["ship_id"]).mean().values
    feats["n_fish_sectors"] = fsec_set.apply(len).reindex(feats.index).fillna(0).astype(int).values
    feats["frac_fish_pings"] = fishing.groupby(pings["ship_id"]).mean().values
    # most common sector (string) for the ship
    feats["sector_mode"] = (
        pings[pings["_sector"] >= 0].groupby("ship_id")["_sector_id"]
        .agg(lambda s: s.mode().iloc[0] if len(s.mode()) else "")
        .reindex(feats.index).fillna("").values
    )
    feats["_fish_sectors"] = fsec_set.reindex(feats.index).apply(
        lambda v: v if isinstance(v, set) else set()
    )
    print(f"[{split}] sectors done", flush=True)

    # --- port geometry on sampled pings ---
    ports = pd.read_csv(os.path.join(DATA, "ports.csv"))
    samp = sampled_pings(pings, per_ship=40)
    plat, plon = ports["lat"].values, ports["lon"].values
    dmin = np.full(len(samp), np.inf)
    nearest = np.zeros(len(samp), dtype=int)
    for j in range(len(ports)):
        d = haversine_km(samp["lat"].values, samp["lon"].values, plat[j], plon[j])
        upd = d < dmin
        dmin[upd] = d[upd]
        nearest[upd] = j
    samp = samp.assign(_dport=dmin, _port=nearest)
    sg = samp.groupby("ship_id")
    feats["port_dist_min_km"] = sg["_dport"].min().reindex(feats.index).values
    feats["port_dist_median_km"] = sg["_dport"].median().reindex(feats.index).values
    feats["frac_ping_near_port_5km"] = (samp["_dport"] < 5).groupby(samp["ship_id"]).mean().reindex(feats.index).values
    feats["frac_ping_near_port_2km"] = (samp["_dport"] < 2).groupby(samp["ship_id"]).mean().reindex(feats.index).values
    feats["nearest_port_kind"] = ports["kind"].values[sg["_port"].first().reindex(feats.index).fillna(0).astype(int).values]
    feats["nearest_port_region"] = ports["region"].values[sg["_port"].first().reindex(feats.index).fillna(0).astype(int).values]
    print(f"[{split}] ports done", flush=True)

    # --- protected zones on sampled pings (<=30/ship) ---
    pz = pd.read_csv(os.path.join(DATA, "protected_zones.csv"))
    samp30 = sampled_pings(pings, per_ship=30)
    sx, sy = samp30["lon"].values, samp30["lat"].values
    in_zone = np.zeros(len(samp30), dtype=bool)
    zones = pz.groupby("zone_id")
    for zid, z in zones:
        vx, vy = z["lon"].values, z["lat"].values
        m = (sx >= vx.min()) & (sx <= vx.max()) & (sy >= vy.min()) & (sy <= vy.max())
        if not m.any():
            continue
        in_zone[m] |= point_in_polygon_np(sx[m], sy[m], vx, vy)
    samp30 = samp30.assign(_inzone=in_zone)
    zg = samp30.groupby("ship_id")["_inzone"]
    feats["frac_ping_in_zone"] = zg.mean().reindex(feats.index).fillna(0).values
    feats["in_zone_any"] = (zg.max().reindex(feats.index).fillna(0) > 0).astype(int).values
    print(f"[{split}] protected zones done", flush=True)

    # --- vessels registry ---
    ves = pd.read_csv(os.path.join(DATA, "vessels.csv"))
    owner_cnt = ves["owner_id"].value_counts()
    ves["owner_ship_count"] = ves["owner_id"].map(owner_cnt)
    ves = ves.set_index("ship_id")
    feats = feats.join(ves[["vessel_type", "flag", "length_m", "gross_tonnage", "year_built", "has_imo", "owner_ship_count"]], how="left")
    print(f"[{split}] vessels joined", flush=True)

    # --- registry history ---
    rh = pd.read_csv(os.path.join(DATA, "registry_history.csv"), parse_dates=["date"])
    rhg = rh.groupby("ship_id")
    rhf = pd.DataFrame({
        "n_flag_changes": rhg.apply(lambda d: (d["field"] == "flag").sum(), include_groups=False),
        "n_name_changes": rhg.apply(lambda d: (d["field"] == "name").sum(), include_groups=False),
        "n_reg_changes": rhg.size(),
        "last_change": rhg["date"].max(),
    })
    feats = feats.join(rhf, how="left")
    feats[["n_flag_changes", "n_name_changes", "n_reg_changes"]] = feats[
        ["n_flag_changes", "n_name_changes", "n_reg_changes"]
    ].fillna(0)
    feats["has_reg_history"] = (feats["n_reg_changes"] > 0).astype(int)
    feats["days_since_last_change"] = (
        pd.to_datetime(feats["track_start"], unit="s") - feats["last_change"]
    ).dt.total_seconds() / 86400.0
    feats = feats.drop(columns=["last_change"])
    print(f"[{split}] registry history done", flush=True)

    # --- port calls ---
    pc = pd.read_csv(os.path.join(DATA, "port_calls.csv"), parse_dates=["arrival", "departure"])
    pcg = pc.groupby("ship_id")
    pcf = pd.DataFrame({
        "n_port_calls": pcg.size(),
        "n_call_ports": pcg["port_id"].nunique(),
        "last_departure": pcg["departure"].max(),
        "first_arrival": pcg["arrival"].min(),
    })
    feats = feats.join(pcf, how="left")
    feats["n_port_calls"] = feats["n_port_calls"].fillna(0)
    feats["n_call_ports"] = feats["n_call_ports"].fillna(0)
    feats["days_last_dep_to_track"] = (
        pd.to_datetime(feats["track_start"], unit="s") - feats["last_departure"]
    ).dt.total_seconds() / 86400.0
    feats = feats.drop(columns=["last_departure", "first_arrival"])
    print(f"[{split}] port calls done", flush=True)

    # --- licences ---
    lic = pd.read_csv(os.path.join(DATA, "licences.csv"), parse_dates=["valid_from", "valid_to"])
    licg = lic.groupby("ship_id")
    licf = pd.DataFrame({
        "n_licences": licg.size(),
        "n_lic_sectors": licg["sector_id"].nunique(),
        "n_lic_gears": licg["gear"].nunique(),
    })
    # validity overlapping the track window
    tstart = pd.to_datetime(feats["track_start"], unit="s")
    tend = pd.to_datetime(feats["track_end"], unit="s")
    lic = lic.set_index("ship_id")
    lic["valid_overlap"] = (lic["valid_from"] <= tend.reindex(lic.index)) & (
        lic["valid_to"] >= tstart.reindex(lic.index)
    )
    # NOTE: the two lines above align by ship_id index; recompute properly below
    lic_valid = lic[lic["valid_overlap"]]
    valid_sectors = lic_valid.groupby(level=0)["sector_id"].agg(set)
    feats = feats.join(licf, how="left")
    feats[["n_licences", "n_lic_sectors", "n_lic_gears"]] = feats[
        ["n_licences", "n_lic_sectors", "n_lic_gears"]
    ].fillna(0)
    feats["has_licence"] = (feats["n_licences"] > 0).astype(int)
    feats["has_valid_licence"] = valid_sectors.reindex(feats.index).notna().astype(int).values
    # fished in a sector covered by a *valid* licence?
    vs = valid_sectors.reindex(feats.index)
    feats["fish_in_valid_lic_sector"] = [
        1 if (isinstance(v, set) and len(v & fs) > 0) else 0
        for v, fs in zip(vs, feats["_fish_sectors"])
    ]
    feats["n_valid_lic_sectors"] = vs.apply(lambda v: len(v) if isinstance(v, set) else 0).values
    feats = feats.drop(columns=["_fish_sectors"])
    print(f"[{split}] licences done", flush=True)

    feats = feats.reset_index()
    out = os.path.join(CACHE, f"features_{split}.csv")
    feats.to_csv(out, index=False)
    print(f"[{split}] wrote {out} {feats.shape}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "test"])
    args = ap.parse_args()
    build(args.split)
