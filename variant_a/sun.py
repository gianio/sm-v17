"""Measured sunshine without the mountain shadow of the station that measured it.

The measured hours of the live forcing (obs.py) used to average the W/m² of
the nearest SwissMetNet stations. A station whose valley loses the sun in
December reads little on a cloudless day, and the average carried that shadow
to every weather point around it, open south faces at 2400 m included: half
of the 135 points got more than 15 % too little sun on clear December days,
one in five more than 30 %. The cell's own shadow (terrain.shade_fraction)
then came on top.

What is carried now is how CLEAR the sky was: measured / what this station
would get from a cloudless sky behind its own skyline. Only hours in which
the station can see the sun count.

    clearness  c = G / G_clear(station, own horizon)        0 .. 1.15
    at a point G = mean(c) * G_clear(point, free horizon)

and the shadow at the spot comes in once, on the map. Along the height bands
the same clear sky gives a little more sun higher up (band_factor).

Checked in snow-research-2 (hindcast/strahlung/ergebnisse.md): at 135
stations, each left out in turn, above 1500 m in December and January the
error falls from 46 to 36 W/m² (clear hours 57 to 34).

Clear sky: ESRA (Rigollier et al. 2000) with a turbidity per month and height
fitted to 194'653 cloudless hours of those stations (winters 2020-2026; May
to October carried on from April and November), and the diffuse part fitted to
104'220 hours of the 83 stations that measure it -- over snow the sky is three
times as bright as ESRA alone says.

data/station_horizon.json holds the skylines (72 directions, 0.1 degree) of
the SwissMetNet and IMIS stations, from the Copernicus GLO-30 elevation model
at 50 m; built by hindcast/strahlung/stationshorizont.py in snow-research-2.
Hour keys are the END of their hour, as everywhere in the forcing.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from . import config

HORIZON_FILE = config.DATA_DIR / "station_horizon.json"
FREE_MIN = 0.95          # share of the hour the station must see the sun
CLEAR_MIN = 40.0         # W/m²: below this the ratio says nothing
C_MAX = 1.15             # broken cloud beside the sun can exceed a clear sky
GAP_H = 3                # dawn and dusk take the clearness of an hour this near
SUBSTEPS = 5             # sun positions per hour

SOLAR_CONST = 1361.0
LINKE_Z = (450.0, 950.0, 1450.0, 2050.0, 3000.0)
LINKE = ((2.04, 1.70, 1.46, 1.32, 1.22), (2.14, 1.81, 1.53, 1.32, 1.17), (2.42, 2.18, 1.78, 1.54, 1.27),
         (2.59, 2.35, 1.95, 1.68, 1.36), (2.75, 2.50, 2.10, 1.82, 1.50), (2.90, 2.65, 2.25, 1.95, 1.60),
         (2.90, 2.65, 2.25, 1.95, 1.60), (2.85, 2.60, 2.20, 1.95, 1.60), (2.65, 2.40, 2.05, 1.85, 1.60),
         (2.45, 2.25, 1.95, 1.80, 1.60), (2.27, 2.13, 1.91, 1.75, 1.59), (2.07, 1.81, 1.59, 1.46, 1.37))


def position(doy, hour, lat, lon):
    """(elevation, azimuth) of the sun in degrees; hour UTC, decimal (NOAA, no refraction)."""
    g = 2 * np.pi / 365.0 * (doy - 1 + (hour - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    ha = np.radians((hour * 60 + eqt + 4 * lon) / 4 - 180)
    la = np.radians(lat)
    s = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    az = np.degrees(np.arctan2(np.sin(ha), np.cos(ha) * np.sin(la) - np.tan(decl) * np.cos(la))) + 180
    return np.degrees(np.arcsin(np.clip(s, -1, 1))), az % 360


def turbidity(doy, z):
    """Linke turbidity at height z, linear between mid-months and heights."""
    x = (doy - 15.0) / 30.4375
    k = np.floor(x).astype(int)
    t = x - k
    m = np.array([np.interp(z, LINKE_Z, row) for row in LINKE])
    return m[k % 12] * (1 - t) + m[(k + 1) % 12] * t


def clear_sky(h, z, doy):
    """(direct, normal to the beam; diffuse, horizontal) W/m² of a cloudless sky."""
    h, tl = np.asarray(h, float), turbidity(doy, z)
    p = np.exp(-z / 8434.5)                                  # less air above
    hp = np.maximum(h, 0.0)
    s = np.sin(np.radians(hp))
    m = p / (s + 0.50572 * (hp + 6.07995) ** -1.6364)
    dr = np.where(m <= 20, 1.0 / (6.6296 + 1.7513 * m - 0.1202 * m ** 2 + 0.0065 * m ** 3 - 0.00013 * m ** 4),
                  1.0 / (10.4 + 0.718 * m))
    i0 = SOLAR_CONST * (1 + 0.03344 * np.cos(2 * np.pi * doy / 365.25 - 0.048869))
    dni = i0 * np.exp(-0.8662 * tl * m * dr)
    tl = tl * p
    trd = -0.015843 + 0.030543 * tl + 0.0003797 * tl ** 2
    a0 = 0.26463 - 0.061581 * tl + 0.0031408 * tl ** 2
    a0 = np.where(a0 * trd < 0.002, 0.002 / np.maximum(trd, 1e-6), a0)
    a1 = 2.0402 + 0.018945 * tl - 0.011161 * tl ** 2
    a2 = -1.3025 + 0.039231 * tl + 0.0085079 * tl ** 2
    total = dni * s + np.maximum(i0 * trd * np.maximum(a0 + a1 * s + a2 * s ** 2, 0.0), 0.0)
    dhi = np.minimum(129.0 * np.exp(-0.078 * z / 1000.0) * s ** 0.636, 0.95 * total)
    up = s > 0
    return np.where(up, (total - dhi) / np.maximum(s, 1e-6), 0.0), np.where(up, dhi, 0.0)


@lru_cache(maxsize=1)
def horizons():
    """{"SMN:DAV": skyline in degrees, 72 directions from north clockwise}."""
    try:
        d = json.loads(HORIZON_FILE.read_text())
    except (OSError, ValueError):
        return {}
    return {k: np.array(v, float) / 10.0 for k, v in d["stations"].items()}


def clear_hours(times, lat, lon, z, horizon=None):
    """(W/m² on the flat, share of the hour the sun is not behind the skyline)
    under a cloudless sky, for each hour key. No horizon: a free one."""
    t = np.array(times, "datetime64[m]").astype("datetime64[h]") - 1
    day = t.astype("datetime64[D]")
    doy = (day - t.astype("datetime64[Y]")).astype(int) + 1.0
    hour = (t - day).astype(int)
    direct, seen, diffuse, free, up = (np.zeros(len(t)) for _ in range(5))
    for i in range(SUBSTEPS):
        h, az = position(doy, hour + (i + 0.5) / SUBSTEPS, lat, lon)
        dni, dhi = clear_sky(h, z, doy)
        sun = h > (0.0 if horizon is None else
                   np.interp(az, np.arange(len(horizon) + 1) * 360.0 / len(horizon), np.append(horizon, horizon[0])))
        beam = dni * np.sin(np.radians(np.maximum(h, 0.0)))
        direct += beam; seen += beam * sun; diffuse += dhi
        free += sun & (h > 0); up += h > 0
    direct, seen, diffuse = direct / SUBSTEPS, seen / SUBSTEPS, diffuse / SUBSTEPS
    free = np.where(up > 0, free / np.maximum(up, 1), 0.0)
    if horizon is None:
        return direct + diffuse, free
    sky = float(np.mean(np.cos(np.radians(horizon)) ** 2))   # part of the sky above the skyline
    return seen + diffuse * sky + 0.5 * (1 - sky) * (direct + diffuse), free


def clearness(series, times, lat, lon, z, horizon):
    """{hour: 0..1.15} of one station's measured {hour: W/m²}; an hour behind
    its skyline, or too dim to tell, is missing."""
    clear, free = clear_hours(times, lat, lon, z, horizon)
    return {k: min(C_MAX, max(0.0, series[k] / c)) for k, c, f in zip(times, clear, free)
            if k in series and f > FREE_MIN and c > CLEAR_MIN}


def add_clearness(stations, times):
    """Station series "kc" (clearness) beside the measured "sw", where the
    skyline is known. Returns the number of stations that have it."""
    hz, n = horizons(), 0
    for s in stations:
        h = hz.get(f"{s.net}:{s.code}")
        if h is not None and s.s.get("sw"):
            s.s["kc"] = clearness(s.s["sw"], times, s.lat, s.lon, s.elev, h)
            n += bool(s.s["kc"])
    return n


def _near(kc, i):
    """Clearness of hour i, else of the nearest hour at most GAP_H away."""
    for d in range(GAP_H + 1):
        for j in (i - d, i + d):
            if 0 <= j < len(kc) and kc[j] is not None:
                return kc[j]
    return None


def at_point(times, kc, raw, lat, lon, z, horizon=None):
    """[W/m² or None] at a point from the clearness `kc` of its hours (None:
    no station could tell). Dawn and dusk take the nearest hour's clearness;
    without one the averaged W/m² `raw` stand, as before. An hour nobody
    measured (raw None) stays None: the forecast keeps it. `horizon`: only for
    a point that IS a station (calib.py), otherwise the map shades it."""
    clear, _ = clear_hours(times, lat, lon, z, horizon)
    out = []
    for i, (r, g) in enumerate(zip(raw, clear)):
        c = _near(kc, i) if g > 0 and r is not None else None
        out.append(r if r is None or (g > 0 and c is None) else 0.0 if g <= 0 else c * float(g))
    return out


def band_factor(times, lat, lon, z_ref, z):
    """Cloudless sun at height z over that at z_ref, per hour key (1 at night)."""
    a, b = clear_hours(times, lat, lon, z_ref)[0], clear_hours(times, lat, lon, z)[0]
    return np.where(a > 5.0, b / np.maximum(a, 5.0), 1.0)
