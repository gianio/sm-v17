"""Measured weather for the hours already past, outside Switzerland.

INCA (GeoSphere Austria, CC BY 4.0, dataset.api.hub.geosphere.at, no key):
hourly analyses on a 1 km grid, stations and radar laid over a model, about an
hour after the fact and back to 2011. It covers Austria and the Italian Alps
east of Lake Maggiore (45.8 N, 8.1 E); further west the past hours stay those
of ICON-CH2 (our archive, Open-Meteo).

For each weather point the cell close by whose ground lies nearest the
point's reference height gives precipitation, wind, humidity, radiation and
temperature, so next to nothing has to be moved in height. Each elevation
band gets the temperature of cells at ITS height as well (like elevtemp.py
does with ICON in the forecast hours): inversions and cold pools as measured
instead of a fixed lapse rate. Cloud cover, which the longwave needs, is
worked out from the radiation against a clear sky and bridged over the night.

The service takes 240 requests an hour and a million values each: a cycle
(14 days) is one or two requests, a season a few dozen. Off: OBS_FORCING=0.
"""
from __future__ import annotations

import csv
import io
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np

ENABLED = os.environ.get("OBS_FORCING", "1") != "0"
URL = "https://dataset.api.hub.geosphere.at/v1/timeseries/historical/inca-v1-1h-1km"
CRS = 31287                                   # cell centres at whole kilometres
E0, E1, N0, N1 = 24000, 716000, 224000, 616000     # the grid less its rim
PARAMS = ("T2M", "RH2M", "RR", "GL", "UU", "VV")
MAX_VALUES = 250_000                          # the service allows a million; smaller ones side by side are quicker
WORKERS = 3                                   # of 5 requests a second
MAX_POINTS = 150                              # keeps the address short enough
RADIUS_KM = 8.0
BAND_DZ = 150.0                               # a band without a cell this near in height has none
ISO = "%Y-%m-%dT%H:%M"


def cells(grid, wps, radius_km=RADIUS_KM):
    """{wp: {"ref": (e, n, elev), "bands": {band: (e, n, elev)}}} for the
    weather points INCA covers; elev is our DEM's mean over the 1 km cell."""
    from pyproj import Transformer
    from .precip import _to_lv03
    to = Transformer.from_crs(4326, CRS, always_xy=True)
    back = Transformer.from_crs(CRS, 4326, always_xy=True)
    z = np.asarray(grid.elevation, float)
    ok = np.isfinite(z)
    # running sums: the mean over the 4 x 4 grid cells around any spot
    S = np.pad(np.where(ok, z, 0.0), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    C = np.pad(ok.astype(float), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    top = grid.yll + grid.nr * grid.cs
    r = int(radius_km)
    de, dn = np.meshgrid(np.arange(-r, r + 1) * 1000, np.arange(-r, r + 1) * 1000)
    near = np.hypot(de, dn) <= radius_km * 1000
    de, dn = de[near], dn[near]
    out = {}
    for w in wps:
        e, n = to.transform(w["lon"], w["lat"])
        e, n = round(e / 1000) * 1000 + de, round(n / 1000) * 1000 + dn
        lon, lat = back.transform(e, n)
        x, y = _to_lv03(np.asarray(lat), np.asarray(lon))
        c = np.round((x - grid.xll) / grid.cs).astype(int)
        q = np.round((top - y) / grid.cs).astype(int)
        inside = ((e >= E0) & (e <= E1) & (n >= N0) & (n <= N1)
                  & (c >= 2) & (c <= grid.nc - 2) & (q >= 2) & (q <= grid.nr - 2))
        if not inside.any():
            continue
        e, n, c, q, d = e[inside], n[inside], c[inside], q[inside], np.hypot(de, dn)[inside] / 1000
        box = lambda A: A[q + 2, c + 2] - A[q - 2, c + 2] - A[q + 2, c - 2] + A[q - 2, c - 2]
        cnt = box(C)
        el = np.where(cnt >= 8, box(S) / np.maximum(cnt, 1), np.nan)
        if not np.isfinite(el).any():
            continue

        def best(h):
            i = int(np.nanargmin(np.abs(el - h) + 15.0 * d))     # 1 km farther ~ 15 m off in height
            return int(e[i]), int(n[i]), round(float(el[i]), 1)
        bands = {}
        for b in w["bands"]:
            k = best(b)
            if abs(k[2] - b) <= BAND_DZ:
                bands[int(b)] = k
        out[w["id"]] = {"ref": best(w["ref_elev"]), "bands": bands}
    return out


def _get(params, t0, t1, pts, tries=4):
    import requests
    q = ([("parameters", p) for p in params]
         + [("start", t0.strftime(ISO)), ("end", t1.strftime(ISO)), ("output_format", "csv")]
         + [("lat_lon", f"{la:.5f},{lo:.5f}") for la, lo in pts])
    err = None
    for k in range(tries):
        try:
            r = requests.get(URL, params=q, timeout=120, headers={"User-Agent": "snow-forcing/1.0"})
            if r.status_code == 200:
                return r.text
            err = f"HTTP {r.status_code} {r.text[:120]}"
            if r.status_code not in (429, 500, 502, 503, 504):
                break
            wait = float(r.headers.get("ratelimit-reset") or 0)
        except requests.RequestException as ex:
            err, wait = f"{type(ex).__name__}", 0
        time.sleep(min(60.0, max(wait, 3.0 * 2 ** k)))
    raise RuntimeError(f"INCA: {err}")


def parse(text, params, n_pts, hours):
    """(hours, points, params) array from the service's CSV. The rows come
    point by point in the order asked for, each with its hours in order."""
    pos = {t: i for i, t in enumerate(hours)}
    A = np.full((len(hours), n_pts, len(params)), np.nan, np.float32)
    rd = csv.reader(io.StringIO(text))
    head = [h.split(" ")[0] for h in next(rd)]
    col = [head.index(p) for p in params]
    k, last, seen = -1, None, None
    for row in rd:
        if len(row) < len(head):
            continue
        t, where = row[0][:16], (row[head.index("lat")], row[head.index("lon")])
        # a new point: another place, or the same cell again from its first hour
        if where != last or t == seen:
            k, last, seen = k + 1, where, t
        i = pos.get(t)
        if i is None or k >= n_pts:
            continue
        for j, c in enumerate(col):
            if row[c] not in ("", "nan", "NaN"):
                A[i, k, j] = float(row[c])
    if k != n_pts - 1:
        raise RuntimeError(f"INCA: {k + 1} points came back, {n_pts} asked for")
    return A


def fetch(params, keys, t0, t1):
    """{cell: (hours, params) array} and the list of hours, t0 .. t1."""
    from pyproj import Transformer
    back = Transformer.from_crs(CRS, 4326, always_xy=True)
    keys = sorted(set((k[0], k[1]) for k in keys))
    hours = [t0 + timedelta(hours=i) for i in range(int((t1 - t0).total_seconds() // 3600) + 1)]
    out = {k: np.full((len(hours), len(params)), np.nan, np.float32) for k in keys}
    jobs = []
    for a in range(0, len(keys), MAX_POINTS):
        part = keys[a:a + MAX_POINTS]
        step = max(24, MAX_VALUES // (len(params) * len(part)))
        jobs += [(part, b, hours[b:b + step]) for b in range(0, len(hours), step)]

    def one(job):
        part, b, hh = job
        ll = [back.transform(*k)[::-1] for k in part]
        return part, b, parse(_get(params, hh[0], hh[-1], ll), params, len(part), [h.strftime(ISO) for h in hh])
    with ThreadPoolExecutor(WORKERS) as ex:
        for part, b, A in ex.map(one, jobs):
            for i, k in enumerate(part):
                out[k][b:b + len(A)] = A[:, i]
    return out, [h.strftime(ISO) for h in hours]


def clear_sky(t, lat, lon, elev):
    """Global radiation [W/m2] under a clear sky, mean over the hour ending at t."""
    g = 0.0
    for m in (50, 30, 10):
        u = t - timedelta(minutes=m)
        d = u.timetuple().tm_yday
        x = 2 * math.pi * (d - 81) / 364.0
        eot = 9.87 * math.sin(2 * x) - 7.53 * math.cos(x) - 1.5 * math.sin(x)
        ha = math.radians(15.0 * (u.hour + u.minute / 60.0 + lon / 15.0 + eot / 60.0 - 12.0))
        dec = math.radians(23.45 * math.sin(2 * math.pi * (284 + d) / 365.0))
        la = math.radians(lat)
        s = math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(ha)
        if s > 0.02:
            g += 1098.0 * s * math.exp(-0.057 / s) * (1.0 + 6e-5 * elev) / 3.0
    return g


def cloud(times, gl, lat, lon, elev):
    """Cloud cover [%] from the radiation (Kasten & Czeplak 1980); nights and
    low sun between the last and the next value, in a straight line. INCA's
    radiation is that of the full hour itself (on clear days it follows the
    sun best there), not the mean of the hour before."""
    c = np.full(len(times), np.nan)
    for i, t in enumerate(times):
        if not np.isfinite(gl[i]):
            continue
        g0 = clear_sky(datetime.strptime(t, ISO) + timedelta(minutes=30), lat, lon, elev)
        if g0 > 120.0:
            c[i] = 100.0 * min(1.0, max(0.0, (1.0 - gl[i] / g0) / 0.75)) ** (1 / 3.4)
    ok = np.isfinite(c)
    return np.interp(np.arange(len(c)), np.flatnonzero(ok), c[ok]) if ok.any() else c


def bridge(a, most=24):
    """Gaps of up to `most` hours in a straight line; longer ones stay open
    (Open-Meteo is asked for those days). The service had one outage of 13
    hours in autumn 2026."""
    ok = np.isfinite(a)
    if ok.all() or not ok.any():
        return a
    i = np.arange(len(a))
    left = np.maximum.accumulate(np.where(ok, i, -10 ** 6))
    right = np.minimum.accumulate(np.where(ok, i, 10 ** 6)[::-1])[::-1]
    return np.where(ok | (right - left - 1 > most), a, np.interp(i, i[ok], a[ok]))


def build(grid, wps, t0, t1=None):
    """Blocks like obs.build, the band temperatures like elevtemp.build, and a
    summary: measured hours t0 < hour <= t1 (default: now)."""
    now = datetime.now(timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0)
    t1 = min(t1 or now, now)
    if not ENABLED or t1 <= t0 or not wps:
        return {}, {}, {"used": False}
    cl = cells(grid, wps)
    if not cl:
        return {}, {}, {"used": False, "why": "outside INCA"}
    t0 = t0.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    main, hours = fetch(PARAMS, [c["ref"] for c in cl.values()], t0, t1)
    temps, _ = fetch(("T2M",), [b for c in cl.values() for b in c["bands"].values()], t0, t1)
    num = lambda a, d: [None if not np.isfinite(v) else round(float(v), d) for v in a]
    W, obs, bands, n_ok = {w["id"]: w for w in wps}, {}, {}, 0
    for wid, c in cl.items():
        w = W[wid]
        A = main[c["ref"][:2]].T
        ta, rh, rr, u, v = (bridge(A[j]) for j in (0, 1, 2, 4, 5))
        gl, cc = A[3].copy(), cloud(hours, A[3], w["lat"], w["lon"], c["ref"][2])
        if np.isfinite(cc).all():                       # missing hours: the sun through the cloud around them
            for i in np.flatnonzero(~np.isfinite(gl)):
                gl[i] = (clear_sky(datetime.strptime(hours[i], ISO) + timedelta(minutes=30), w["lat"], w["lon"], c["ref"][2])
                         * (1 - 0.75 * (cc[i] / 100) ** 3.4))
        sw = np.where(np.isfinite(gl), gl, 0.0)
        sw = np.where(np.isfinite(gl), (sw + np.r_[sw[:1], sw[:-1]]) / 2, np.nan)   # mean of the hour before
        sp = np.hypot(u, v)
        obs[wid] = {"time": list(hours),
                    "temperature_2m": num(ta + -0.0065 * (w["ref_elev"] - c["ref"][2]), 2),
                    "relative_humidity_2m": num(rh, 1), "precipitation": num(np.maximum(rr, 0), 3),
                    "wind_speed_10m": num(sp, 2),
                    "wind_direction_10m": num(np.degrees(np.arctan2(-u, -v)) % 360, 0),
                    "shortwave_radiation": num(np.maximum(sw, 0), 1),
                    "cloud_cover": num(cc, 0),
                    "own_bands": True}
        n_ok += int(np.isfinite(main[c["ref"][:2]]).all(1).sum())
        bands[wid] = {b: {t: (float(x), float(b - k[2])) for t, x in zip(hours, temps[k[:2]][:, 0]) if np.isfinite(x)}
                      for b, k in c["bands"].items()}
    return obs, bands, {"used": True, "source": "INCA, GeoSphere Austria, CC BY 4.0", "points": len(cl), "of": len(wps),
                        "from": hours[0], "to": hours[-1], "share": round(n_ok / (len(cl) * len(hours)), 3),
                        "bands": sum(len(b) for b in bands.values())}


def join_bands(measured, forecast):
    """Band temperatures of both, the measured hours first."""
    if not measured:
        return forecast
    out = {w: {b: dict(s) for b, s in x.items()} for w, x in (forecast or {}).items()}
    for w, x in measured.items():
        for b, s in x.items():
            out.setdefault(w, {}).setdefault(b, {}).update(s)
    return out
