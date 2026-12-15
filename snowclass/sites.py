"""Schneeklassen an vielen einzelnen Orten und Zeitpunkten (z. B. Beobachtungsprofile).

Statt eines Kartenausschnitts: um jeden Ort ein kleiner 50-m-Ausschnitt
(PATCH x PATCH Zellen), mit eigenem Gelaende (Horizont, Windexposition,
Rauigkeit). Nahe Orte bilden eine Gruppe; jede Gruppe laeuft mit ihren
eigenen SwissMetNet-Stationen (automatisch nach Rolle gewaehlt) vom
Saisonbeginn bis zum letzten Zeitpunkt, und zu jedem gewuenschten Zeitpunkt
wird das Regelwerk an der Zelle des Ortes ausgewertet.

    from snowclass.sites import Site, run_sites
    res = run_sites([Site(id, lat, lon, t_utc, elev, aspect, slope), ...], season_start, cache)

Pro Ort zwei Zellen: die naechste zur Koordinate und die im Umkreis, die
Hoehe/Exposition/Neigung der Beobachtung am besten trifft (Koordinaten von
Profilen sind oft nur ungefaehr, der Hang zaehlt).
"""
from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import classes as C
from . import rulebook
from .config import Region, load_params
from .engine import CellForcing, SurfaceState, step
from .simulate import terrain_forms
from .solar import slope_irradiance, sun_position
from .stations import StationDownscaler, _get, load_stations, station_meta
from .terrain import WIND_DIRS, build_terrain

PATCH = 9                  # Zellen je Seite (9 x 50 m = 450 m)
BUFFER_M = 4000.0          # Gelaende rundherum fuer Horizont/Windexposition
GROUP_KM = 15.0            # Orte naeher als das teilen sich Stationen und Lauf
INVENTORY = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/ogd-smn_meta_datainventory.csv"
PARAM = {"T": "tre200h0", "P": "rre150h0", "wind": "fkl010h0", "sw": "gre000h0"}


@dataclass
class Site:
    id: str
    lat: float
    lon: float
    t: datetime                       # UTC
    elev: float | None = None
    aspect: float | None = None       # Grad
    slope: float | None = None        # Grad
    E: float = 0.0
    N: float = 0.0
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------- Stationen


def _inventory(cache_dir: Path) -> dict:
    """station -> {parameter: (since, till)}."""
    txt = _get(INVENTORY, Path(cache_dir) / "smn" / "inventory.csv", 24 * 7)
    inv: dict = {}
    for r in csv.DictReader(io.StringIO(txt), delimiter=";"):
        def d(s):
            try:
                return datetime.strptime(s[:10], "%d.%m.%Y").replace(tzinfo=timezone.utc)
            except (ValueError, TypeError):
                return None
        inv.setdefault(r["station_abbr"], {})[r["parameter_shortname"]] = (d(r["data_since"]), d(r["data_till"]))
    return inv


def pick_roles(E: float, N: float, z_max: float, start: datetime, end: datetime, meta: dict,
               inv: dict) -> dict:
    """Stationen fuer einen Ort, nach Rolle:
    temperature  bis 7 naechste (< 45 km) + die naechste ueber dem hoechsten Punkt (< 70 km)
    precipitation  die 2 naechsten (< 30 km)
    wind         die 2 naechsten ueber 1400 m (< 70 km), sonst die 2 naechsten
    radiation    die 2 naechsten (< 60 km)"""
    rows = []
    for a, m in meta.items():
        try:
            e, n, z = (float(m["station_coordinates_lv95_east"]), float(m["station_coordinates_lv95_north"]),
                       float(m["station_height_masl"]))
        except (KeyError, ValueError):
            continue
        rows.append((math.hypot(e - E, n - N) / 1000.0, a, z))
    rows.sort()

    def has(a, var):
        since, till = inv.get(a, {}).get(PARAM[var], (None, None))
        return since is not None and since <= start and (till is None or till >= end)

    def near(var, k, max_km, cond=lambda z: True):
        return [a for d, a, z in rows if d <= max_km and has(a, var) and cond(z)][:k]

    temp = near("T", 7, 45)
    above = near("T", 1, 70, lambda z: z >= z_max)
    temp = list(dict.fromkeys(temp + above)) or near("T", 4, 150)
    wind = near("wind", 2, 70, lambda z: z >= 1400) or near("wind", 2, 70)
    return {"temperature": temp, "precipitation": near("P", 2, 30) or near("P", 2, 80),
            "wind": wind or near("wind", 2, 150), "radiation": near("sw", 2, 60) or near("sw", 2, 150)}


# ---------------------------------------------------------------- Gelaende


class _Cells:
    """Zellen mehrerer Ausschnitte als eine flache Liste -- dieselbe Schnittstelle,
    die engine/stations erwarten (elev, lat, lon, ...), Form (1, n)."""

    def __init__(self, terrs):
        cat = lambda name, ax=-1: np.concatenate(  # noqa: E731
            [getattr(t, name).reshape(*getattr(t, name).shape[:-2], -1) for t in terrs], axis=ax)
        self.elev, self.slope, self.aspect = cat("elev")[None], cat("slope")[None], cat("aspect")[None]
        self.svf, self.rough = cat("svf")[None], cat("rough")[None]
        self.tpi_s, self.tpi_l = cat("tpi_s")[None], cat("tpi_l")[None]
        self.lat, self.lon = cat("lat")[None], cat("lon")[None]
        self.horizon = cat("horizon")[:, None, :]
        self.sx, self.sx_near = cat("sx")[:, None, :], cat("sx_near")[:, None, :]

    @property
    def shape(self):
        return self.elev.shape


def _patch(site: Site, res: float, cache_dir: Path):
    h = PATCH * res / 2
    E0 = round((site.E - h) / res) * res
    N0 = round((site.N - h) / res) * res
    reg = Region(key=f"site_{int(E0)}_{int(N0)}", name=site.id, bounds=(E0, N0, E0 + PATCH * res, N0 + PATCH * res),
                 res=res, horizon_buffer_m=BUFFER_M)
    return build_terrain(reg, Path(cache_dir) / "sites")


def _pick_cells(terr, site: Site, res: float) -> tuple[int, int]:
    """(naechste Zelle, bestpassende Zelle) im Ausschnitt, flacher Index."""
    ny, nx = terr.shape
    e0, n0, e1, n1 = terr.region.bounds
    j = int(np.clip((site.E - e0) // res, 0, nx - 1))
    i = int(np.clip((n1 - site.N) // res, 0, ny - 1))
    nearest = i * nx + j
    z, sl, asp = terr.elev.ravel(), terr.slope.ravel(), terr.aspect.ravel()
    jj, ii = np.meshgrid(np.arange(nx), np.arange(ny))
    dist = np.hypot(jj - j, ii - i).ravel() * res
    cost = dist / 150.0
    if site.elev is not None:
        cost = cost + np.abs(z - site.elev) / 50.0
    if site.slope is not None:
        cost = cost + np.abs(sl - site.slope) / 8.0
    if site.aspect is not None and (site.slope is None or site.slope >= 5):
        da = np.abs((asp - site.aspect + 180) % 360 - 180)
        cost = cost + da / 45.0 * np.clip(sl / 15.0, 0, 1)
    return nearest, int(np.argmin(cost))


# ---------------------------------------------------------------- Lauf


def _groups(sites: list[Site]) -> list[list[Site]]:
    """Greedy: Orte im Umkreis GROUP_KM um den ersten freien Ort."""
    left = sorted(sites, key=lambda s: (s.E, s.N))
    out = []
    while left:
        c = left.pop(0)
        g = [c] + [s for s in left if math.hypot(s.E - c.E, s.N - c.N) <= GROUP_KM * 1000]
        left = [s for s in left if s not in g]
        out.append(g)
    return out


def run_group(sites: list[Site], start: datetime, cache_dir: Path, params: dict | None = None,
              res: float = 50.0, log=print) -> list[dict]:
    params = params or load_params()
    pe, pr, pt = params["engine"], params["rules"], params["terrain"]
    cache_dir = Path(cache_dir)
    # Gelaende: ein Ausschnitt je eindeutigem Ort
    by_patch, terrs, offsets, cells_of = {}, [], [], {}
    n = 0
    for s in sites:
        key = (round(s.E / res), round(s.N / res))
        if key not in by_patch:
            t = _patch(s, res, cache_dir)
            by_patch[key] = (len(terrs), t)
            terrs.append(t)
            offsets.append(n)
            n += t.elev.size
        k, t = by_patch[key]
        a, b = _pick_cells(t, s, res)
        cells_of[s.id] = (offsets[k] + a, offsets[k] + b)
    cells = _Cells(terrs)
    end = max(s.t for s in sites) + timedelta(hours=1)
    # Stationen
    meta, inv = station_meta(cache_dir), _inventory(cache_dir)
    E = float(np.mean([s.E for s in sites]))
    N = float(np.mean([s.N for s in sites]))
    roles = pick_roles(E, N, float(cells.elev.max()), start, end, meta, inv)
    abbrs = sorted({a for v in roles.values() for a in v})
    sts = load_stations(abbrs, cache_dir, since=start - timedelta(hours=1), until=end)
    src = StationDownscaler(sts, cells, roles, pe, start, end)
    log(f"  Gruppe: {len(sites)} Profile, {len(terrs)} Orte, {n} Zellen, Stationen {','.join(abbrs)}, "
        f"{len(src.times)} h")
    # Zeitpunkte -> Profile
    want: dict = {}
    for s in sites:
        tt = s.t.replace(minute=0, second=0, microsecond=0) + (timedelta(hours=1) if s.t.minute >= 30 else timedelta())
        want.setdefault(tt, []).append(s)
    # Lauf
    forms = terrain_forms(cells, pt)
    slope, aspect = cells.slope.ravel(), cells.aspect.ravel()
    horizon = cells.horizon.reshape(cells.horizon.shape[0], -1)
    svf, z = cells.svf.ravel(), cells.elev.ravel()
    sx = 0.5 * cells.sx.reshape(WIND_DIRS, -1) + 0.5 * cells.sx_near.reshape(WIND_DIRS, -1)
    expo_dir = np.clip(np.clip(-sx / pt["sx_scale"], -1, 1) + 0.35 * forms["ridge"] - 0.35 * forms["gully"], -1, 1)
    idx = np.arange(n)
    valid = slope <= pe["max_slope_snow"]
    lat0, lon0 = float(cells.lat.mean()), float(cells.lon.mean())
    state = SurfaceState.empty(n)
    out = []
    for h, t in enumerate(src.times):
        w = src.hour(h)
        zen, az = sun_position(t - timedelta(minutes=30), lat0, lon0)
        G = slope_irradiance(w["dir"], w["dif"], zen, az, slope, aspect, horizon, svf)
        k = np.round(w["wdir"] / (360.0 / WIND_DIRS)).astype(int) % WIND_DIRS
        step(state, CellForcing(T=w["T"], RH=w["RH"], P=w["P"], wind=w["wind"], expo=expo_dir[k, idx],
                                dz_wind=w["dz_wind"], G=G, cloud=w["cloud"], svf=svf, z=z,
                                shelter=forms["gully"]), pe)
        if t in want:
            cls, conf, sec, rid, act = rulebook.evaluate(state, forms, pr, valid)
            for s in want[t]:
                rec = {"id": s.id, "t": t.isoformat(), "stations": abbrs}
                for tag, c in zip(("near", "best"), cells_of[s.id]):
                    rec[tag] = {"class": C.KEYS[cls[c]] if cls[c] < len(C.KEYS) else None,
                                "rule": int(rid[c]), "conf": round(float(conf[c]), 2),
                                "second": C.KEYS[sec[c]] if sec[c] < len(C.KEYS) else None,
                                "hs": round(float(state.hs[c]), 1), "elev": round(float(z[c])),
                                "slope": round(float(slope[c]), 1), "aspect": round(float(aspect[c])),
                                "state": rulebook.explain(state, act, c)}
                out.append(rec)
    missing = {s.id for s in sites} - {r["id"] for r in out}
    for sid in missing:
        out.append({"id": sid, "error": "Zeitpunkt ausserhalb der Messreihe"})
    return out


def run_sites(sites: list[Site], start: datetime, cache_dir: Path, params: dict | None = None,
              log=print) -> list[dict]:
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    for s in sites:
        s.E, s.N = tr.transform(s.lon, s.lat)
    sites = [s for s in sites if 2480000 < s.E < 2840000 and 1070000 < s.N < 1300000]
    out = []
    groups = _groups(sites)
    log(f"{len(sites)} Profile in {len(groups)} Gruppen")
    for g in groups:
        try:
            out += run_group(g, start, cache_dir, params, log=log)
        except Exception as e:                                  # eine Gruppe stoppt nicht alles
            log(f"  Gruppe mit {len(g)} Profilen: {type(e).__name__}: {e}")
            out += [{"id": s.id, "error": f"{type(e).__name__}: {e}"} for s in g]
    return out
