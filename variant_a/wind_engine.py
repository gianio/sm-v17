"""What the wind did to the snow, spot by spot on a 50 m map.

Four states, the way a skier meets them:

  BLOWN     part of the new snow is gone, the rest lies uneven ("verblasen")
  STRIPPED  exposed spot: most of the new snow is gone, the old hard surface
            is out ("abgetragen")
  PRESSED   not gone, but packed by the wind: slab or lid, hardly any loose
            snow ("windgepresst")
  DRIFTED   fresh wind-blown snow came on top ("abgelagert", Triebschnee)

The two indices of wind.py know the wind of a weather point and which way a
slope faces. This engine adds what decides on the ground: how exposed the spot
is and whether its shape loses or collects drifting snow. Two steps:

1. Per weather point, height band and hour (`series`): `moved`, the cm of loose
   snow the wind has carried off a free ridge of the area, and `trace`, the
   share of the new snow that was, for as long as it still shows (0..1).
   Past hours use the wind MEASURED at the free-standing mountain stations
   (data/wind_stations.csv), each converted to the same exposure and height
   before averaging (`transport`); hours without a measurement -- the forecast
   -- use the model's wind at that height (`model_drive`).
2. Per spot (`spot`): two fixed 50 m maps (data/wind_maps.zip) carry the rest.
   `exposure` says how hard it blows there, `catch` what the shape of the
   ground does with drifting snow (a hump loses, a hollow collects); closed
   forest is sheltered in both. The slope adds lee and windward for the wind
   direction of the day.

Only the two numbers of step 1 and the wind direction travel in the pack, as
metrics of every run (METS wind_*); the app and the tile Worker run `spot`
themselves (vaHiEngine.windSpot), from the constants in the pack index.

Calibrated on measured snow depths (airborne maps around Davos, 10 winters),
the SLF bulletin's drift-snow problem and field reports of the surface; numbers
and limits: snow-research-2, hindcast/wind/ergebnisse.md. It is the usual
pattern of a winter, not the trace of a single storm, and says nothing about
stability.
"""
from __future__ import annotations

import csv
import io
import math
import os
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import config, forcing, wind

ENABLED = os.environ.get("WIND_ENGINE", "1") != "0"      # 0: the layer keeps wind.py's indices
STATIONS_PATH = config.DATA_DIR / "wind_stations.csv"
MAPS_PATH = config.DATA_DIR / "wind_maps.zip"

# --- step 1: snow on the move, per weather point and band -------------------
U_T = 5.0                       # m/s, hourly mean at the sensor: from here on snow moves
K, POWER = 0.003, 0.6           # share of the loose snow moved in an hour = 1 - exp(-K q^POWER)
TAU_LOOSE_H = 48.0              # new snow stays loose this long at -6 degC (e-folding)
AGE_T = (-12.0, -6.0, -2.0, 0.5, 3.0)      # ... times this factor at other air temperatures
AGE_F = (1.4, 1.0, 0.55, 0.25, 0.10)
# A trace stays while the snow it is made of is still loose, then fades in 4
# days, or under 10 cm of new snow. Without new snow, open ground stays pressed
# for 5-9 days after a storm at -5 to -10 degC, for 2-4 days around 0 degC.
TAU_TRACE_H, TRACE_CM = 96.0, 10.0
CM_FELT = 1.0                   # less moved (and still loose) snow than this leaves no new trace
SETTLED = 0.93                  # new snow after its first hours against its density when falling
E0 = 0.71                       # exposure of a free ridge station (median): the reference of step 1
KZ = 0.9                        # ln q per km of height
L_KM, H_M = 10.0, 600.0         # reach of a station: distance, height difference
W_MIN = 0.005                   # stations weighing less than this together (50 km away): the model's wind
FACTOR_MAX = 8.0                # a single station is scaled up at most this much
CREST = 1.0                     # free ridge against the model's free-air wind at its height
HISTORY_DAYS = 14               # days of weather before the first frame that count
DIR_H = 48                      # the wind direction is the mean of the last two days

# --- step 2: the spot -------------------------------------------------------
LEE = 0.4                       # cm gained per cm moved, 30 degrees steep and right in the lee
NET_MIN, NET_MAX = -1.3, 1.6
LITTLE, MUCH = 0.30, 0.60       # trace at the spot: from here "blown", from here "pressed"
GONE = 0.5                      # stripped: at least half of the new snow is gone
CM_DRIFT = 5.0                  # drifted: at least 5 cm came on top
# catch where the map has none (below 1300 m, abroad), from the exposure alone
CATCH_E = (-0.50, -0.34, -0.24, -0.14, -0.05, 0.05, 0.14, 0.26, 0.42, 0.58, 0.77)
CATCH_C = (1.09, 0.85, 0.55, 0.29, 0.07, -0.10, -0.24, -0.43, -0.64, -0.82, -1.02)
# wet snow or a sun crust on top hides blown and pressed snow
BOUND = 0.5

NONE, BLOWN, STRIPPED, PRESSED, DRIFTED = 0, 4, 5, 6, 7      # ids of classify.WIND_LABELS

# --- the two fixed maps: Web Mercator tiles, grey, 256 x 512 -----------------
# upper half exposure = (byte - 50) * 0.1, lower half catch = (byte - 20) * 0.1,
# 0 = no value. The archive (tools/build_wind_maps.py) holds zoom 11 = 53 m per
# pixel; the export adds every n-th pixel of it as zoom 5-10. Not an average:
# drifts are narrow and would vanish from the overview (around Davos, 28 Jan
# 2025: 4 % of the area at zoom 11; at zoom 8 1 % averaged, 3 % picked).
MAPS_VERSION = "v1"             # in the path: the app keeps the tiles for good
MAPS_DIR = f"terrain/wind/{MAPS_VERSION}"
MAP_ZMIN, MAP_ZMAX = 5, 11
STEP, E_ZERO, C_ZERO = 0.1, 50, 20
METRICS = ("wind_moved", "wind_trace", "wind_dx", "wind_dy")


# ------------------------------------------------------------------- step 1
def drive(u):
    """q = max(u - U_T, 0)^3 in m3/s3; a missing wind stays NaN."""
    return np.maximum(np.asarray(u, float) - U_T, 0.0) ** 3


def ageing(ta):
    """Share of the loose snow still loose an hour later (air temperature, degC)."""
    f = np.interp(np.asarray(ta, float), AGE_T, AGE_F)
    return np.exp(-1.0 / np.maximum(TAU_LOOSE_H * f, 2.0))


def series(new_cm, ta, q):
    """(moved cm, trace 0..1), both (places, hours), from hourly new snow,
    air temperature and drive on a free ridge."""
    new_cm, ta, q = (np.asarray(x, float) for x in (new_cm, ta, q))
    n = new_cm.shape[0]
    loose, offered, gone, trace = (np.zeros(n) for _ in range(4))
    moved_out = np.zeros(new_cm.shape, np.float32)
    trace_out = np.zeros(new_cm.shape, np.float32)
    age = ageing(ta)
    share = 1.0 - np.exp(-K * np.maximum(q, 0.0) ** POWER)
    for t in range(new_cm.shape[1]):
        a, p = age[:, t], new_cm[:, t]
        loose = loose * a + p
        b = loose * share[:, t]
        offered = offered * a + p
        gone = gone * a + b
        loose = loose - b
        trace = np.maximum(trace * np.exp(-1.0 / TAU_TRACE_H - p / TRACE_CM),
                           np.where(gone >= CM_FELT, gone / np.maximum(offered, 1e-3), 0.0))
        moved_out[:, t], trace_out[:, t] = gone, trace
    return moved_out, trace_out


def load_stations(path: Path | None = None):
    """{(net, code): (e, n, z, exposure)} of the free-standing mountain
    stations (LV95 metres), or {} without the table."""
    p = Path(path or STATIONS_PATH)
    if not p.exists():
        return {}
    with p.open(encoding="utf-8") as f:
        rows = csv.DictReader(ln for ln in f if not ln.startswith("#"))
        return {(r["net"], r["code"]): (float(r["e"]), float(r["n"]), float(r["z"]), float(r["exposure"]))
                for r in rows}


def weights(e, n, z, st):
    """(places, stations) weight of each station by distance and height difference."""
    e, n, z = (np.atleast_1d(np.asarray(v, float)) for v in (e, n, z))
    d = np.hypot(e[:, None] - st[:, 0], n[:, None] - st[:, 1]) / 1000.0
    return np.exp(-d / L_KM) * np.exp(-((z[:, None] - st[:, 2]) / H_M) ** 2)


def transport(q, w, st, z):
    """(places, hours) drive on a free ridge at height z. Each station is
    first converted to the reference exposure and that height, then averaged
    -- q, not the wind: the gusty ridge hours must count. NaN without a
    station in reach."""
    z = np.atleast_1d(np.asarray(z, float))
    ok = np.isfinite(q)
    f = np.minimum(np.exp(E0 - st[:, 3] + KZ * (z[:, None] - st[:, 2]) / 1000.0), FACTOR_MAX)
    den = w @ ok.astype(float)
    return np.where(den > W_MIN, ((w * f) @ np.where(ok, q, 0.0)) / np.maximum(den, 1e-12), np.nan)


def direction(q, dw, w):
    """(places, hours) sine and cosine sums of where the drifting wind comes
    from; both 0 without a station."""
    ok = np.isfinite(q) & np.isfinite(dw)
    r = np.radians(np.where(ok, dw, 0.0))
    g = np.where(ok, np.where(ok, q, 0.0) + 1.0, 0.0)      # + 1: a direction in calm hours too
    return w @ (g * np.sin(r)), w @ (g * np.cos(r))


def model_drive(hourly, i, z):
    """(drive, FROM-direction) on a free ridge at height z in hour i from the
    weather model: the 10 m wind of the point or, when stronger, the free-air
    wind at that height. None without either."""
    u = (hourly.get("wind_speed_10m") or [None] * (i + 1))[i]
    d = (hourly.get("wind_direction_10m") or [None] * (i + 1))[i]
    fa = wind.free_air(hourly, i, z)
    if fa and (u is None or CREST * fa[0] > u):
        u, d = CREST * fa[0], fa[1]
    if u is None:
        return None
    return float(drive(u)), d


def _filled(v, default):
    """Gaps in an hourly row filled from the hour before (or after)."""
    v = np.array([np.nan if x is None else float(x) for x in v], float)
    ok = np.isfinite(v)
    if not ok.any():
        return np.full(v.shape, default)
    idx = np.where(ok, np.arange(len(v)), -1)
    np.maximum.accumulate(idx, out=idx)
    idx[idx < 0] = int(np.argmax(ok))
    return v[idx]


def new_snow(precip_mm, ta, rh, z):
    """cm of new snow from hourly precipitation: the rain share is the
    snowpack run's own (forcing.liquid_fraction, wet bulb), the density falls
    with the temperature (Hedstrom and Pomeroy 1998: 72 kg/m3 at -6.5 degC,
    110 at -0.5). Against the depth gains of 125 IMIS snow fields,
    17.-28.12.2026: the same sum, day by day r 0.85."""
    p = np.maximum(np.nan_to_num(np.asarray(precip_mm, float)), 0.0)
    out = np.zeros(p.shape)
    for i in np.flatnonzero(p > 0):
        rho = 67.92 + 51.25 * math.exp(min(ta[i], 2.0) / 2.59)
        out[i] = p[i] * (1.0 - forcing.liquid_fraction(ta[i], rh[i], z)) * 100.0 * SETTLED / rho
    return out


def bands(wps, elevs, frames, wp_hourly, stations=None, obs_blocks=None, pscale=None, factors=None):
    """Step 1 for the whole matrix.

    `elevs`: {wp id: [band heights]}; `stations`: obs.Obs with hourly vw / dw
    (measured hours); `obs_blocks`: measured hours at the points, they reach
    back before the forcing of a carried state; `pscale`, `factors`: the
    precipitation factors the snowpack runs got (forcing.build_forcing_matrix).

    Returns ({(wp id, height): (frames, 4) array of METRICS}, summary).
    """
    obs_blocks, pscale, factors = obs_blocks or {}, pscale or {}, factors or {}
    fmt = "%Y-%m-%dT%H:00"
    last = max(frames).replace(minute=0, second=0, microsecond=0)
    first = min(frames).replace(minute=0, second=0, microsecond=0) - timedelta(days=HISTORY_DAYS)
    hours = [first + timedelta(hours=i) for i in range(int((last - first).total_seconds() // 3600) + 1)]
    keys = [t.strftime(fmt) for t in hours]
    pos = {k: i for i, k in enumerate(keys)}
    nh = len(keys)

    # measured wind of the free stations as (stations, hours)
    table = load_stations()
    use = [(s, table[(s.net, s.code)]) for s in stations or [] if (s.net, s.code) in table and s.s.get("vw")]
    st = np.array([t for _, t in use], float).reshape(-1, 4)
    vw, dw = np.full((len(use), nh), np.nan), np.full((len(use), nh), np.nan)
    for i, (s, _) in enumerate(use):
        for a, q in ((vw, "vw"), (dw, "dw")):
            for k, v in (s.s.get(q) or {}).items():
                j = pos.get(k)
                if j is not None and v is not None:
                    a[i, j] = v
    q_st = drive(vw)

    # the replay factors also make up for how dense SNOWPACK's new snow is
    # (1.3 over the whole network); against measured depth gains only their
    # regional pattern counts (station error 40 % -> 32 %)
    f_net = math.exp(sum(math.log(v[0]) for v in pscale.values()) / len(pscale)) if pscale else 1.0

    rows, new, tas, qs, sx, sy = [], [], [], [], [], []
    n_meas = n_model = 0
    for w in wps:
        h, ob = wp_hourly.get(w["id"]), obs_blocks.get(w["id"])
        zs = list(elevs.get(w["id"]) or [])
        if not h or not h.get("time") or not zs:
            continue
        ref = w["ref_elev"]
        hk = [t[:13] + ":00" for t in h["time"]]
        jh = np.array([pos.get(k, -1) for k in hk])
        inside = jh >= 0
        # precipitation: the forcing's hours, before them the measured ones
        # that a run from a carried state no longer needs
        f1 = factors.get(w["id"], 1.0)
        f_meas, f_fc = ((v / f_net for v in pscale[w["id"]]) if w["id"] in pscale
                        else (f1, f1 * config.PRECIP_BASE_FACTOR))
        meas = forcing.measured_precip_hours(ob)
        hp = forcing.apply_pscale(h, meas, f_meas, f_fc)["precipitation"]
        pr, rh, t0 = ([None] * nh for _ in range(3))
        for var, a, f in (("precipitation", pr, f_meas), ("relative_humidity_2m", rh, 1.0),
                          ("temperature_2m", t0, 1.0)):
            for k, v in zip((ob or {}).get("time") or [], (ob or {}).get(var) or []):
                j = pos.get(k)
                if j is not None and v is not None:
                    a[j] = v * f
        for var, a in (("precipitation", hp), ("relative_humidity_2m", h.get("relative_humidity_2m") or [])):
            tgt = pr if var == "precipitation" else rh
            for j, v in zip(jh, a):
                if j >= 0 and v is not None:
                    tgt[j] = v
        rh = _filled(rh, 80.0)
        p_mm = np.array([0.0 if v is None else float(v) for v in pr])
        W = weights([w["e_lv95"]] * len(zs), [w["n_lv95"]] * len(zs), zs, st) if len(st) else np.zeros((len(zs), 0))
        Q = transport(q_st, W, st, zs) if len(st) else np.full((len(zs), nh), np.nan)
        X, Y = direction(q_st, dw, W) if len(st) else (np.zeros((len(zs), nh)), np.zeros((len(zs), nh)))
        for b, z in enumerate(zs):
            ta = [None if v is None else v + config.TA_LAPSE_K_PER_M * (z - ref) for v in t0]
            for j, v in zip(jh, forcing._lapsed(h, z - ref, z_ref=ref)["temperature_2m"]):
                if j >= 0 and v is not None:
                    ta[j] = v
            ta = _filled(ta, -5.0)
            q, x, y = Q[b].copy(), X[b].copy(), Y[b].copy()
            for i in np.flatnonzero(inside):
                j = jh[i]
                no_station = not np.isfinite(q[j])
                if not no_station and (x[j] or y[j]):
                    continue
                m = model_drive(h, i, z)
                if m is None:
                    continue
                if no_station:
                    q[j] = m[0]
                    n_model += 1
                if m[1] is not None:
                    x[j], y[j] = math.sin(math.radians(m[1])), math.cos(math.radians(m[1]))
            n_meas += int(np.isfinite(Q[b]).sum())
            q = np.nan_to_num(q)
            r = np.hypot(x, y)
            g = np.where(r > 0, (q + 1.0) / np.maximum(r, 1e-12), 0.0)
            rows.append((w["id"], z))
            new.append(new_snow(p_mm, ta, rh, z)); tas.append(ta); qs.append(q)
            sx.append(x * g); sy.append(y * g)
    summ = {"used": False}
    if not rows:
        return {}, summ
    moved, trace = series(np.array(new), np.array(tas), np.array(qs))
    cx = np.cumsum(np.pad(np.array(sx), ((0, 0), (1, 0))), 1)
    cy = np.cumsum(np.pad(np.array(sy), ((0, 0), (1, 0))), 1)
    out = np.zeros((len(rows), len(frames), len(METRICS)), np.float32)
    for f, t in enumerate(frames):
        j = pos[t.replace(minute=0, second=0, microsecond=0).strftime(fmt)]
        j0 = max(0, j + 1 - DIR_H)
        x, y = cx[:, j + 1] - cx[:, j0], cy[:, j + 1] - cy[:, j0]
        r = np.maximum(np.hypot(x, y), 1e-12)
        out[:, f, 0], out[:, f, 1] = moved[:, j], trace[:, j]
        # the direction as two parts, 0..1 like every other byte of the pack:
        # they blend between points and bands without a jump at north
        out[:, f, 2], out[:, f, 3] = 0.5 + 0.5 * x / r, 0.5 + 0.5 * y / r
    summ = {"used": True, "stations": len(use), "bands": len(rows),
            "measured_share": round(n_meas / max(1, n_meas + n_model), 3), "maps": MAPS_VERSION}
    return {k: out[i] for i, k in enumerate(rows)}, summ


def apply(runs, results, frames, wp_hourly, mets, wps, stations=None, obs_blocks=None,
          pscale=None, factors=None):
    """Fill the wind_* columns of every run's metric block (all slopes of a
    band get the same: the slope comes in at the spot). Returns the summary
    for the manifest."""
    ix = [mets.index(k) for k in METRICS]
    elevs = {}
    for r in runs:
        if results.get(r["id"]) is not None:
            elevs.setdefault(r["wp"], set()).add(float(r["elev"]))
    val, summ = bands(wps, {k: sorted(v) for k, v in elevs.items()}, frames, wp_hourly,
                      stations, obs_blocks, pscale, factors)
    for r in runs:
        res = results.get(r["id"])
        if res is None:
            continue
        v = val.get((r["wp"], float(r["elev"])))
        res[0][:, ix] = (0.0, 0.0, 0.5, 0.5) if v is None else v
    return summ


# ------------------------------------------------------------------- step 2
def spot(moved, trace, exposure, catch, slope, aspect, dx, dy, bound=0.0):
    """(state, cm drifted in) for any number of spots.

    exposure, catch: the fixed maps (catch NaN = none: from the exposure);
    slope, aspect: degrees; dx, dy: the wind direction metrics; bound: 0..1,
    the surface is wet or a sun crust -- then blown and pressed do not show.

    vaHiEngine.windSpot (pipeline/interactive_export.py) is the same, line by line.
    """
    moved, trace, exposure, slope, aspect, dx, dy, bound = np.broadcast_arrays(
        *(np.asarray(v, float) for v in (moved, trace, exposure, slope, aspect, dx, dy, bound)))
    catch = np.broadcast_to(np.asarray(catch, float), moved.shape)
    # from the free ridge to the spot, the law of an hour applied to the whole trace
    here = 1.0 - np.clip(1.0 - trace, 1e-6, 1.0) ** np.exp(POWER * (exposure - E0))
    x, y = 2.0 * dx - 1.0, 2.0 * dy - 1.0
    r = np.hypot(x, y)
    a = np.radians(aspect)
    towards = np.where(r > 0.05, (np.sin(a) * x + np.cos(a) * y) / np.maximum(r, 1e-9), 0.0)
    lee = np.clip(-np.tan(np.radians(slope)) / math.tan(math.radians(30.0)) * towards, -1.0, 1.0)
    c = np.where(np.isfinite(catch), catch, np.interp(exposure, CATCH_E, CATCH_C))
    net = np.clip(c + LEE * lee, NET_MIN, NET_MAX)
    cm = np.maximum(net, 0.0) * moved
    free = bound < BOUND
    out = np.zeros(moved.shape, np.uint8)
    out[(here >= LITTLE) & free] = BLOWN
    out[(here >= MUCH) & free] = PRESSED
    out[(here >= MUCH) & (-net * trace >= GONE)] = STRIPPED
    out[cm >= CM_DRIFT] = DRIFTED
    return out, cm


def grid_states(m, exposure, catch, slope, aspect):
    """Class ids (classify.WIND_LABELS) for the metric fields of
    matrix.grid_frames. Same rule as vaHiEngine.clsWind."""
    from . import classify
    crust = (m["sun_crust"] >= 0.5) & (m["powder_depth_cm"] < classify.SK_POWDER_MIN)
    bound = (m["surface_lw"] > classify.SK_WET_LWC) | crust
    out, _ = spot(m["wind_moved"], m["wind_trace"], exposure, catch, slope, aspect,
                  m["wind_dx"], m["wind_dy"], bound.astype(float))
    out[~(m["total_hs_cm"] >= classify.THIN_COVER_HS)] = NONE
    return out


def pack_info(maps):
    """What the app and the tile Worker need for `spot` (pack/index.json).
    tiles: [x, y] of every tile of the deepest zoom."""
    return {"maps": f"{MAPS_DIR}/{{z}}/{{x}}/{{y}}.png", "zmin": MAP_ZMIN, "zmax": MAP_ZMAX,
            "tiles": sorted(list(t) for t in maps.tiles), "step": STEP, "e_zero": E_ZERO, "c_zero": C_ZERO,
            "e0": E0, "power": POWER, "lee": LEE, "net": [NET_MIN, NET_MAX],
            "little": LITTLE, "much": MUCH, "gone": GONE, "cm": CM_DRIFT, "bound": BOUND,
            "catch_e": list(CATCH_E), "catch_c": list(CATCH_C)}


# ----------------------------------------------------------------- the maps
class Maps:
    """The two fixed maps, read from the archive of zoom-11 tiles."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path or MAPS_PATH)
        self.zip = zipfile.ZipFile(self.path)
        self.tiles = {tuple(int(v) for v in n[:-4].split("/")[1:]): n
                      for n in self.zip.namelist() if n.startswith(f"{MAP_ZMAX}/") and n.endswith(".png")}
        self._read = {}

    def tile(self, x, y):
        """(2, 256, 256) bytes of a zoom-11 tile, or None where there is none."""
        if (x, y) not in self._read:
            t = None
            if (x, y) in self.tiles:
                from PIL import Image
                t = np.asarray(Image.open(io.BytesIO(self.zip.read(self.tiles[(x, y)])))).reshape(2, 256, 256)
            self._read[(x, y)] = t
        return self._read[(x, y)]

    def at(self, lat, lon):
        """(exposure, catch) at WGS84 places; exposure 0 and catch NaN where
        the maps have no value."""
        lat, lon = (np.atleast_1d(np.asarray(v, float)) for v in (lat, lon))
        n = 2 ** MAP_ZMAX
        r = np.radians(lat)
        gx = (lon + 180.0) / 360.0 * n
        gy = (1.0 - np.log(np.tan(r) + 1.0 / np.cos(r)) / math.pi) / 2.0 * n
        tx, ty = np.floor(gx).astype(int), np.floor(gy).astype(int)
        px, py = (np.clip(((g - t) * 256).astype(int), 0, 255) for g, t in ((gx, tx), (gy, ty)))
        raw = np.zeros((2, len(gx)), np.uint8)
        for k in np.unique(tx * n + ty):
            t = self.tile(int(k // n), int(k % n))
            if t is not None:
                i = np.flatnonzero(tx * n + ty == k)
                raw[:, i] = t[:, py[i], px[i]]
        return decode(raw)

    def unpack(self, out_dir: Path):
        """The tiles of every zoom as files under `out_dir`, with the licence
        notice of the archive. Returns their number."""
        from PIL import Image
        out_dir = Path(out_dir)
        low = {}
        for (x, y), name in self.tiles.items():
            f = out_dir / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(self.zip.read(name))
            t = self.tile(x, y)
            for z in range(MAP_ZMIN, MAP_ZMAX):
                k = 2 ** (MAP_ZMAX - z)
                s, a, b = 256 // k, (y % k) * 256 // k, (x % k) * 256 // k
                low.setdefault((z, x // k, y // k), np.zeros((2, 256, 256), np.uint8))[
                    :, a:a + s, b:b + s] = t[:, k // 2::k, k // 2::k]
        for (z, x, y), t in low.items():
            f = out_dir / str(z) / str(x) / f"{y}.png"
            f.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(t.reshape(512, 256), "L").save(f, optimize=True)
        for name in self.zip.namelist():
            if name.endswith(".txt"):
                (out_dir / name).write_bytes(self.zip.read(name))
        return len(self.tiles) + len(low)


def encode(exposure, catch):
    """(2, ...) bytes of the two maps; NaN = no value."""
    return np.stack([np.where(np.isfinite(v), np.clip(np.round(np.nan_to_num(v) / STEP) + z, 1, 255), 0)
                     for v, z in ((exposure, E_ZERO), (catch, C_ZERO))]).astype(np.uint8)


def decode(raw):
    """(exposure, catch) from (2, ...) bytes."""
    e, c = np.asarray(raw, float)
    return np.where(e > 0, (e - E_ZERO) * STEP, 0.0), np.where(c > 0, (c - C_ZERO) * STEP, np.nan)


def load_maps(path: Path | None = None):
    """Maps, or None without the file (the layer then keeps wind.py's classes)."""
    try:
        return Maps(path)
    except (OSError, zipfile.BadZipFile):
        return None
