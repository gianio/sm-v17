#!/usr/bin/env python3
"""MeteoSwiss ICON-CH2 over the whole Alps, for the app's layers outside
Switzerland: temperature, humidity, precipitation, wind and cloud cover.

The model's domain covers the Alps from Nice to Vienna (nearest cell at most
1.4 km away at eleven places checked), so the neighbours' weather comes from the same source as the Swiss
one instead of ~390 Open-Meteo points. Runs in the OGD virtualenv, like
tools/ogd_extract.py, and uses its fetching.

    python tools/ogd_alps.py out_dir [--hours 120] [--points p.json --points-out dir]

out_dir/fc.npz       the newest run, every 3 h, on the 0.03 deg grid of
                     pipeline/alps_fields.py (row 0 = north)
out_dir/arch/<time>.npz   its first hours, one file per step: OGD keeps no
                     past, so these files -- carried from run to run -- are
                     the past days of the map. Shorter leads win.

With --points the hourly series at those points are written too, exactly as
ogd_extract.py does (the forcing of the snowpack pilot): one download, two uses.
"""
from __future__ import annotations
import argparse, datetime as dt, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ogd_extract as ogd                                             # noqa: E402
from pipeline.alps_fields import ALPS_BBOX, GRID_DEG, STEP_H, grid_axes   # noqa: E402

ARCH_LEAD_H = 24          # hours of each run filed for the past days
KEEP_DAYS = 7
CLOUDS = (("cl", "CLCL"), ("cm", "CLCM"), ("ch", "CLCH"))     # low, mid, high


def binner(lat, lon):
    """(bin index per used cell, used cells, nearest cell of every empty bin)."""
    lats, lons = grid_axes()                    # row 0 = north
    ny, nx = len(lats), len(lons)
    r = np.floor((lats[0] + GRID_DEG / 2 - lat) / GRID_DEG).astype(int)
    c = np.floor((lon - (lons[0] - GRID_DEG / 2)) / GRID_DEG).astype(int)
    use = np.flatnonzero((r >= 0) & (r < ny) & (c >= 0) & (c < nx))
    b = r[use] * nx + c[use]
    n = np.bincount(b, minlength=ny * nx)
    empty = np.flatnonzero(n == 0)
    near = np.zeros(0, int)
    if len(empty):
        from scipy.spatial import cKDTree
        k = np.cos(np.radians(46.0))
        la, lo = lats[empty // nx], lons[empty % nx]
        near = cKDTree(np.c_[lat, lon * k]).query(np.c_[la, lo * k])[1]
    return {"b": b, "use": use, "n": np.maximum(n, 1), "empty": empty, "near": near, "shape": (ny, nx)}


def to_grid(B, a):
    """Cell values (..., cells) averaged into the grid's bins (..., ny, nx)."""
    a = np.asarray(a, float)
    flat = a.reshape(-1, a.shape[-1])
    out = np.empty((len(flat), len(B["n"])), np.float32)
    for i, row in enumerate(flat):
        v = np.bincount(B["b"], weights=row[B["use"]], minlength=len(B["n"])) / B["n"]
        v[B["empty"]] = row[B["near"]]
        out[i] = v
    return out.reshape(a.shape[:-1] + B["shape"])


def steps(vals, lead, ref):
    """The run's cell fields -> {field: (steps, cells)} every STEP_H hours.

    Step k stands for the STEP_H hours that END at its time: the
    precipitation of those hours, the other variables at that time."""
    at = {h: i for i, h in enumerate(lead)}
    hs = [h for h in range(STEP_H, max(lead) + 1, STEP_H) if h in at and h - STEP_H in at]
    i1 = [at[h] for h in hs]; i0 = [at[h - STEP_H] for h in hs]
    T = vals["T_2M"][i1]
    T = T - 273.15 if np.nanmean(T) > 150 else T
    if "RELHUM_2M" in vals:
        rh = vals["RELHUM_2M"][i1]
    else:
        td = vals["TD_2M"][i1]
        td = td - 273.15 if np.nanmean(td) > 150 else td
        es = lambda x: np.exp(17.625 * x / (x + 243.04))
        rh = 100.0 * es(td) / es(T)
    out = {"t": T, "rh": np.clip(rh, 0, 100), "p": np.maximum(vals["TOT_PREC"][i1] - vals["TOT_PREC"][i0], 0.0),
           "u": vals["U_10M"][i1], "v": vals["V_10M"][i1]}
    for k, var in CLOUDS:
        c = vals[var][i1]
        out[k] = np.clip(c * 100.0 if np.nanmax(vals[var]) <= 1.01 else c, 0, 100)
    return [ref + dt.timedelta(hours=h) for h in hs], out


def pack(f):
    """Small types: whole percent, the rest as half floats."""
    return {k: (np.round(v).astype(np.uint8) if k in ("rh", "cl", "cm", "ch") else np.asarray(v, np.float16)) for k, v in f.items()}


def save(out, times, g, hs, ref, today=None):
    out = Path(out); (out / "arch").mkdir(parents=True, exist_ok=True)
    iso = [t.strftime("%Y-%m-%dT%H:%M") for t in times]
    P = pack(g)
    np.savez_compressed(out / "fc.npz", times=np.array(iso), ref=np.array(ref.strftime("%Y-%m-%dT%H:%M")),
                        hs=np.asarray(hs, np.float32), **P)
    n = 0
    for i, t in enumerate(times):
        lead = (t - ref).total_seconds() / 3600
        if lead > ARCH_LEAD_H:
            break
        f = out / "arch" / f"{t:%Y-%m-%dT%H}.npz"
        if f.exists():
            try:
                with np.load(f) as z:
                    if float(z["lead"]) < lead:
                        continue
            except Exception:                            # unreadable: write it again
                pass
        np.savez_compressed(f, lead=np.float32(lead), **{k: v[i] for k, v in P.items()})
        n += 1
    old = (today or ref) - dt.timedelta(days=KEEP_DAYS)
    for f in (out / "arch").glob("*.npz"):
        try:
            if dt.datetime.strptime(f.stem, "%Y-%m-%dT%H") < old:
                f.unlink()
        except ValueError:
            pass
    print(f"alps: run {ref:%Y-%m-%d %H} UTC, {len(times)} steps of {STEP_H} h, {n} filed, "
          f"fc.npz {(out / 'fc.npz').stat().st_size / 1e6:.1f} MB, "
          f"{len(list((out / 'arch').glob('*.npz')))} steps in the archive", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--hours", type=int, default=120)
    ap.add_argument("--points", help="folder with <country>/points.json")
    ap.add_argument("--points-out")
    a = ap.parse_args()
    coll, pts = ogd.COLL["ch2"], {f.parent.name: json.loads(f.read_text()) for f in sorted(Path(a.points).glob("*/points.json"))} if a.points else {}
    want = ["T_2M", "TD_2M", "U_10M", "V_10M", "TOT_PREC"] + [v for _, v in CLOUDS] + (["ASWDIR_S", "ASWDIFD_S", "CLCT"] if pts else [])
    hrs = list(range(0, a.hours + 1, 1 if pts else STEP_H))
    t0 = time.time()
    got = ogd._fetch_all(coll, "ch2", want, hrs)
    miss = [v for v in want if v not in got]
    if miss:
        print(f"alps: {miss} not available -- nothing written"); return 1
    vals, geo = {}, None
    for v in want:
        da, _ = got.pop(v)
        x, lead, ref = ogd._series(da)
        if geo is None:
            geo = (lead, ref, *ogd._latlon(da))
        elif (lead, ref) != geo[:2]:
            print(f"alps: {v} is of another run ({ref}, {geo[1]}) -- nothing written"); return 1
        vals[v] = x
    lead, ref, lat, lon = geo
    print(f"alps: fetched in {time.time() - t0:.0f} s", flush=True)
    hs = np.asarray(ogd._hsurf(coll), float)
    B = binner(lat, lon)
    times, f = steps(vals, lead, ref)
    save(a.out, times, {k: to_grid(B, v) for k, v in f.items()}, to_grid(B, hs), ref)
    if pts:
        import math
        t2 = vals["T_2M"] - (273.15 if np.nanmean(vals["T_2M"]) > 150 else 0.0)
    for reg, plist in pts.items():
        po = Path(a.points_out) / reg; po.mkdir(parents=True, exist_ok=True)
        near = np.zeros(len(lat), bool)
        for p in plist:
            near |= np.hypot(lat - p["lat"], (lon - p["lon"]) * math.cos(math.radians(p["lat"]))) * 111.2 < 11
            i = int(np.nanargmin((lat - p["lat"]) ** 2 + ((lon - p["lon"]) * math.cos(math.radians(p["lat"]))) ** 2))
            h = ogd.to_hourly({v: vals[v][:, i] for v in want}, lead, ref)
            (po / f"{p['id']}.json").write_text(json.dumps({
                "model": "ogd-icon-ch2", "ref_time": f"{ref:%Y-%m-%dT%H:%M}", "cell_elev": round(float(hs[i]), 1),
                "hourly": h}))
        # 2 m temperature of the cells around the points: what each elevation
        # band gets in the forecast hours (variant_a/elevtemp.py)
        np.savez_compressed(po / "t2m_ch2.npz", lat=lat[near].astype(np.float32), lon=lon[near].astype(np.float32),
                            lead=np.asarray(lead, np.float32), t=t2[:, near].astype(np.float16),
                            hsurf=hs[near].astype(np.float32), ref=np.array(f"{ref:%Y-%m-%dT%H:%M}"))
        print(f"alps: {len(plist)} points, {int(near.sum())} cells -> {po}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
