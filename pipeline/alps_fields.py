"""The Alps-wide weather fields of MeteoSwiss ICON-CH2 (tools/ogd_alps.py) for
the app's layers outside Switzerland.

    F = load(dir)                       # archive + newest run, every 3 h
    write(F, out_dir, t0, t1)           # data/alps_{temp,wind,cloud}.json

Each file carries one layer, so the app only loads what is looked at:
  {"v":1, "bounds":[lat_min,lon_min,lat_max,lon_max], "nx","ny", "t0", "step_h":3,
   "n", "mul","off", "delta":1, "nodata":255, "gz":"<base64 gzip uint8>"}
value = byte / mul - off; row 0 = north; "delta": each step is the difference
to the step before it (mod 256), which packs smaller (not for clouds). Step k stands for
the three hours that start at t0 + 3k.
"""
from __future__ import annotations

import base64
import gzip
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

# Westalpen (Nizza/Ecrins) bis Ostalpen (Wien/Graz), Jura bis Apennin-Rand
ALPS_BBOX = {"lon_min": 5.0, "lat_min": 43.6, "lon_max": 16.4, "lat_max": 48.4}
GRID_DEG = 0.03          # ~3 km
STEP_H = 3
_FMT = "%Y-%m-%dT%H:%M"
NODATA = 255
KEYS = ("t", "rh", "p", "u", "v", "cl", "cm", "ch")
UV_STEP = 4              # wind direction: every 4th cell
CLOUD_LV = (6, 6, 7)     # steps of low, mid and high cloud in one byte


def grid_axes():
    """(lats north to south, lons west to east): the cell centres."""
    b = ALPS_BBOX
    return np.arange(b["lat_min"], b["lat_max"], GRID_DEG)[::-1], np.arange(b["lon_min"], b["lon_max"], GRID_DEG)


def load(d):
    """{"time": [step ends], "hs", "t", "rh", "p", "u", "v", "cl", "cm", "ch"} with (n, ny,
    nx) arrays, or None. Steps nobody filed are left out (gaps in `time`)."""
    d = Path(d) if d else None
    if d is None or not (d / "fc.npz").exists():
        return None
    try:
        z = np.load(d / "fc.npz", allow_pickle=False)
        ref = datetime.strptime(str(z["ref"]), _FMT)
        step = {datetime.strptime(str(t), _FMT): i for i, t in enumerate(z["times"])}
        keys = KEYS
        full = {k: z[k] for k in keys}
        rows = {t: {k: full[k][i] for k in keys} for t, i in step.items()}
        for f in sorted((d / "arch").glob("*.npz")):
            t = datetime.strptime(f.stem, "%Y-%m-%dT%H")
            if t <= ref:
                with np.load(f, allow_pickle=False) as a:
                    rows[t] = {k: a[k] for k in keys}
    except Exception as e:                                # noqa: BLE001
        print(f"[ALPS] fields unreadable ({type(e).__name__}: {e})")
        return None
    ts = sorted(rows)
    out = {"time": ts, "ref": ref, "hs": np.asarray(z["hs"], np.float32)}
    for k in keys:
        out[k] = np.stack([np.asarray(rows[t][k], np.float32) for t in ts])
    return out


def _encode(a, mul, off, delta=True):
    """Values -> bytes, NaN -> 255, then the difference to the step before."""
    q = np.where(np.isfinite(a), np.clip(np.round((np.nan_to_num(a) + off) * mul), 0, 254), NODATA).astype(np.uint8)
    if not delta:
        return q
    d = q.copy()
    d[1:] = q[1:] - q[:-1]                               # wraps mod 256
    return d


def clouds(F):
    """Low, mid and high cover in one byte, as the Swiss layer carries them."""
    a, b, c = CLOUD_LV
    q = lambda v, n: np.round(np.clip(v, 0, 100) / 100.0 * (n - 1))
    return q(F["cl"], a) * b * c + q(F["cm"], b) * c + q(F["ch"], c)


def layers(F):
    """{name: (values, mul, off)}: what the three layers show."""
    return {"temp": (F["t"], 2.0, 60.0),                 # half degrees from -60
            "wind": (np.hypot(F["u"], F["v"]), 2.0, 0.0),   # m/s in halves
            "cloud": (clouds(F), 1.0, 0.0)}


def write(F, out_dir, t0: datetime, t1: datetime):
    """The three files for the steps between t0 and t1. Returns the paths."""
    lats, lons = grid_axes()
    g = GRID_DEG / 2
    n = int(round((t1 - t0).total_seconds() / 3600 / STEP_H))
    pos = {t: i for i, t in enumerate(F["time"])}
    out = []
    for name, (a, mul, off) in layers(F).items():
        cube = np.full((n,) + a.shape[1:], np.nan, np.float32)
        for k in range(n):
            i = pos.get(t0 + timedelta(hours=STEP_H * (k + 1)))      # the step that ends there
            if i is not None:
                cube[k] = a[i]
        meta = {"v": 1, "bounds": [round(float(lats[-1] - g), 4), round(float(lons[0] - g), 4),
                                   round(float(lats[0] + g), 4), round(float(lons[-1] + g), 4)],
                "nx": len(lons), "ny": len(lats), "t0": t0.strftime(_FMT), "step_h": STEP_H, "n": n,
                "mul": mul, "off": off, "delta": int(name != "cloud"), "nodata": NODATA,
                "src": "MeteoSchweiz ICON-CH2", "ref": F["ref"].strftime(_FMT)}
        if name == "temp":                               # the height the temperature stands for, in 20 m
            meta["hs_gz"] = _gz(np.clip(np.round(F["hs"] / 20.0), 0, 255).astype(np.uint8))
        if name == "wind":                               # the direction, coarser: u and v in half m/s
            y4, x4 = a.shape[1] // UV_STEP, a.shape[2] // UV_STEP
            uv = np.full((2, n, y4, x4), np.nan, np.float32)
            for k in range(n):
                i = pos.get(t0 + timedelta(hours=STEP_H * (k + 1)))
                if i is not None:
                    for m, c in enumerate(("u", "v")):
                        uv[m, k] = F[c][i][:y4 * UV_STEP, :x4 * UV_STEP].reshape(y4, UV_STEP, x4, UV_STEP).mean((1, 3))
            meta["uv"] = {"nx": x4, "ny": y4, "step": UV_STEP, "mul": 2, "off": 60}
            meta["uv_gz"] = _gz(np.concatenate([_encode(uv[0], 2.0, 60.0), _encode(uv[1], 2.0, 60.0)]))
        if name == "cloud":
            meta["cloud_lv"] = list(CLOUD_LV)
        meta["gz"] = _gz(_encode(cube, mul, off, name != "cloud"))
        p = Path(out_dir) / "data" / f"alps_{name}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(meta, separators=(",", ":")))
        print(f"[ALPS] {p} ({p.stat().st_size // 1024} KB, {int(np.isfinite(cube[:, 0, 0]).sum())}/{n} steps)")
        out.append(p)
    return out


def _gz(a):
    return base64.b64encode(gzip.compress(a.tobytes(), 9)).decode()
