"""Measured weather for the French Alps, from Météo-France's stations.

Hourly station data ("données climatologiques de base - horaires", Licence
Ouverte 2.0, no key), one file per département with the last two calendar
years, renewed every morning: some 340 stations between Nice and Lake Geneva,
about half of them above 1200 m. Same result as regionobs.build (INCA does not
reach France), so the season can be rebuilt without Open-Meteo.

For every hour and weather point:
  temperature, dew point   weighted straight line over height through the
      stations around, plus what the stations at about the same height differ
      from it. Worked out for each elevation band as well: inversions as
      measured instead of a fixed lapse rate.
  precipitation   the gauges around, nearer ones in place and height count more
  wind            likewise; direction from the mean vector
  radiation       some 20 stations measure it: their share of the clear sky,
      times the clear sky at the point; the cloud cover comes from that share

The files end in the early morning of the day they are made; ICON-CH2 (our
archive and the forecast) covers the hours after that.
"""
from __future__ import annotations

import csv
import gzip
import io
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np

from .regionobs import ENABLED, ISO, clear_sky

BASE = "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_{dep}_latest-{a}-{b}.csv.gz"
DEPS = ("04", "05", "06", "26", "38", "73", "74")
VARS = ("T", "U", "RR1", "FF", "DD", "GLO")
REACH_KM = 20.0                # distance at which a station counts 1/e, temperature and wind
REACH_RR_KM = 15.0
MIN_STATIONS = 4
# Gauges stand in the valleys and lose snow to the wind. Share of precipitation
# added per 1000 m the point lies above the gauges.
RR_PER_KM = float(os.environ.get("MF_RR_PER_KM", "0.25"))


def _download(dep, year, tries=4):
    import requests
    err = None
    for b in (year, year - 1):                    # in the first days of a year the old name may still stand
        for k in range(tries):
            try:
                r = requests.get(BASE.format(dep=dep, a=b - 1, b=b), timeout=120, headers={"User-Agent": "snow-forcing/1.0"})
                if r.status_code == 200:
                    return r.content
                err = f"HTTP {r.status_code}"
                if r.status_code in (403, 404):
                    break
            except requests.RequestException as ex:
                err = type(ex).__name__
            time.sleep(3 * 2 ** k)
    raise RuntimeError(f"Météo-France {dep}: {err}")


def parse(raw, t0, t1):
    """{station id: (lat, lon, elevation, {hour: [values of VARS]})} t0..t1;
    values Météo-France marks as doubtful (quality 2) are left out."""
    a, b = t0.strftime("%Y%m%d%H"), t1.strftime("%Y%m%d%H")
    out = {}
    with gzip.open(io.BytesIO(raw), "rt", encoding="utf-8", errors="replace") as h:
        rd = csv.reader(h, delimiter=";")
        ix = {k.strip(): i for i, k in enumerate(next(rd))}
        col = [(ix[v], ix.get("Q" + v)) for v in VARS]
        ks, kla, klo, kz, kt = (ix[k] for k in ("NUM_POSTE", "LAT", "LON", "ALTI", "AAAAMMJJHH"))
        for r in rd:
            t = r[kt]
            if t < a or t > b:
                continue
            v = [float(r[i]) if r[i].strip() and not (q is not None and r[q].strip() == "2") else math.nan for i, q in col]
            if all(map(math.isnan, v)):
                continue
            s = out.get(r[ks])
            if s is None:
                if not r[kz].strip():
                    continue
                s = out[r[ks]] = (float(r[kla]), float(r[klo]), float(r[kz]), {})
            s[3][t] = v
    return out


def stations(t0, t1):
    """Arrays: lat, lon, elevation (S) and values (hours, S, VARS)."""
    year = datetime.now(timezone.utc).year
    with ThreadPoolExecutor(3) as ex:
        st = {}
        for d in ex.map(lambda dep: parse(_download(dep, year), t0, t1), DEPS):
            st.update(d)
    hours = [t0 + timedelta(hours=i) for i in range(int((t1 - t0).total_seconds() // 3600) + 1)]
    pos = {h.strftime("%Y%m%d%H"): i for i, h in enumerate(hours)}
    V = np.full((len(hours), len(st), len(VARS)), np.nan, np.float32)
    for j, s in enumerate(st.values()):
        for t, v in s[3].items():
            V[pos[t], j] = v
    la, lo, z = (np.array([s[k] for s in st.values()], float) for k in range(3))
    return la, lo, z, V, hours


def dewpoint(t, rh):
    g = np.log(np.clip(rh, 3, 100) / 100) + 17.62 * t / (243.12 + t)
    return 243.12 * g / (17.62 - g)


def humidity(t, td):
    return np.clip(100 * np.exp(17.62 * td / (243.12 + td) - 17.62 * t / (243.12 + t)), 3, 100)


def _km(la, lo, lat, lon):
    return np.hypot((la - lat) * 111.2, (lo - lon) * 111.2 * math.cos(math.radians(lat)))


def at_heights(X, z, w, heights):
    """X (hours, S) at a place for several heights: (hours, heights)."""
    ok = np.isfinite(X)
    W, Y = w * ok, np.where(ok, X, 0.0)
    for _ in range(2):                                     # a second time without what sticks out
        sw = W.sum(1)
        zm = (W * z).sum(1) / np.maximum(sw, 1e-9)
        ym = (W * Y).sum(1) / np.maximum(sw, 1e-9)
        dz = z[None] - zm[:, None]
        szz = (W * dz ** 2).sum(1)
        b = (W * dz * (Y - ym[:, None])).sum(1) / np.maximum(szz, 1e-9)
        b = np.where(szz > 200.0 ** 2 * sw, np.clip(b, -0.0098, 0.006), -0.0055)     # K/m, as measured air allows
        res = np.where(ok, Y - ym[:, None] - b[:, None] * dz, 0.0)
        W = W * (np.abs(res) < 9.0)
    out = np.empty((len(X), len(heights)))
    for i, h in enumerate(heights):
        k = W * np.exp(-((z - h) / 250.0) ** 2)
        out[:, i] = ym + b * (h - zm) + (k * res).sum(1) / (k.sum(1) + 0.15)
    out[(ok & (w > 0.02)).sum(1) < MIN_STATIONS] = np.nan
    return out


def around(X, W):
    """Weighted mean over the stations, per hour."""
    ok = np.isfinite(X)
    w = W * ok
    s = w.sum(1)
    return np.where(s > 1e-4, (w * np.where(ok, X, 0)).sum(1) / np.maximum(s, 1e-9), np.nan)


def block(w, la, lo, z, V, hours, kt, skip=None):
    """The measured hours of one weather point and its bands' temperatures.
    `skip`: leave out a station (to test the method on it)."""
    d = _km(la, lo, w["lat"], w["lon"])
    wt = np.exp(-(d / REACH_KM) ** 2) + 1e-3 * (d < 80)
    wr = np.exp(-(d / REACH_RR_KM) ** 2) + 1e-4 * (d < 80)
    if skip is not None:
        wt[skip] = wr[skip] = 0.0
    T, U, RR, FF, DD = (V[:, :, k].astype(float) for k in range(5))
    hs = [w["ref_elev"]] + [float(b) for b in w["bands"]]
    ta = at_heights(T, z, wt, hs)
    td = at_heights(dewpoint(T, U), z, wt, hs[:1])[:, 0]
    dz = (z - w["ref_elev"])
    hr = wr * np.exp(-(dz / 800.0) ** 2)
    up = np.clip(-dz / 1000.0 * RR_PER_KM, -0.3, 0.6)          # the point above the gauge: more falls there
    rr = around(RR * (1 + up), hr)
    hw = wt * np.exp(-(dz / 400.0) ** 2)
    ff = around(FF, hw)
    a = np.radians(DD)
    u, v = around(np.where(FF > 0, FF * np.sin(a), np.nan), hw), around(np.where(FF > 0, FF * np.cos(a), np.nan), hw)
    dd = np.degrees(np.arctan2(u, v)) % 360
    wk = 1.0 / (d + 10.0) ** 2
    if skip is not None:
        wk[skip] = 0.0
    k = around(kt, np.broadcast_to(wk, kt.shape))               # night: between the last and the next value
    i, ok = np.arange(len(k)), np.isfinite(k)
    k = np.interp(i, i[ok], k[ok]) if ok.any() else np.full(len(k), np.nan)
    cs = np.array([clear_sky(h, w["lat"], w["lon"], w["ref_elev"]) for h in hours])
    cc = 100.0 * np.clip((1.0 - k) / 0.75, 0, 1) ** (1 / 3.4)
    return ta, humidity(ta[:, 0], td), rr, ff, dd, k * cs, cc


def clearness(la, lo, z, V, hours):
    """Measured radiation (J/cm2 in the hour before) over the clear sky's."""
    kt = np.full(V.shape[:2], np.nan)
    for j in np.flatnonzero(np.isfinite(V[:, :, 5]).any(0)):
        cs = np.array([clear_sky(h, la[j], lo[j], z[j]) for h in hours])
        kt[:, j] = np.where(cs > 120, np.clip(V[:, j, 5] * 10000 / 3600 / np.maximum(cs, 1), 0, 1.05), np.nan)
    return kt


def build(grid, wps, t0, t1=None):
    """Like regionobs.build."""
    from .regionobs import bridge
    now = datetime.now(timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0)
    t1 = min(t1 or now, now)
    if not ENABLED or t1 <= t0 or not wps:
        return {}, {}, {"used": False}
    t0 = t0.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    la, lo, z, V, hours = stations(t0, t1)
    # the files end before now: keep the hours most stations have
    full = np.isfinite(V[:, :, 0]).sum(1)
    good = np.flatnonzero(full > 0.5 * np.median(full[full > 0])) if (full > 0).any() else []
    if not len(good):
        return {}, {}, {"used": False, "why": "no station data for these days"}
    V, hours = V[:good[-1] + 1], hours[:good[-1] + 1]
    kt = clearness(la, lo, z, V, hours)
    names = [h.strftime(ISO) for h in hours]
    num = lambda a, d: [None if not np.isfinite(v) else round(float(v), d) for v in a]
    obs, bands, share = {}, {}, []
    for w in wps:
        ta, rh, rr, ff, dd, sw, cc = block(w, la, lo, z, V, hours, kt)
        ta, rh, rr, ff, dd = np.column_stack([bridge(x) for x in ta.T]), bridge(rh), bridge(rr), bridge(ff), bridge(dd)
        obs[w["id"]] = {"time": list(names), "temperature_2m": num(ta[:, 0], 2), "relative_humidity_2m": num(rh, 1),
                        "precipitation": num(rr, 3), "wind_speed_10m": num(ff, 2), "wind_direction_10m": num(dd, 0),
                        "shortwave_radiation": num(sw, 1), "cloud_cover": num(cc, 0), "own_bands": True}
        bands[w["id"]] = {int(b): {t: (float(x), 0.0) for t, x in zip(names, ta[:, i + 1]) if np.isfinite(x)}
                          for i, b in enumerate(w["bands"])}
        share.append(np.mean([np.isfinite(x).mean() for x in (ta[:, 0], rh, rr, ff, sw)]))
    return obs, bands, {"used": True, "source": "stations, Météo-France, Licence Ouverte 2.0", "points": len(obs),
                        "of": len(wps), "stations": len(z), "radiation": int(np.isfinite(kt).any(0).sum()),
                        "from": names[0], "to": names[-1], "share": round(float(np.mean(share)), 3)}
