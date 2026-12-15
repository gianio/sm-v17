"""Laeuft die Engine durch alle Stunden und haelt die Kartenzeitpunkte fest."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from . import rules
from .engine import CellForcing, SurfaceState, step
from .solar import slope_irradiance, sun_position
from .terrain import WIND_DIRS


@dataclass
class Frame:
    time: datetime              # UTC
    cls: np.ndarray             # (ny, nx) uint8
    conf: np.ndarray            # (ny, nx) float32
    second: np.ndarray          # (ny, nx) uint8
    probes: dict                # name -> explain()


def run(terrain, source, params: dict, frame_times: set[datetime],
        probes: dict[str, int] | None = None, start: datetime | None = None,
        progress: bool = True) -> list[Frame]:
    pe, pr = params["engine"], params["rules"]
    ny, nx = terrain.shape
    n = ny * nx
    state = SurfaceState.empty(n)
    slope, aspect = terrain.slope.ravel(), terrain.aspect.ravel()
    horizon = terrain.horizon.reshape(terrain.horizon.shape[0], -1)
    svf = terrain.svf.ravel()
    sx = terrain.sx.reshape(WIND_DIRS, -1)
    cells = np.arange(n)
    valid = slope <= pe["max_slope_snow"]
    lat0, lon0 = float(terrain.lat.mean()), float(terrain.lon.mean())

    frames: list[Frame] = []
    T = len(source.times)
    for h, t in enumerate(source.times):
        if start is not None and t <= start:
            continue
        w = source.hour(h)
        zen, az = sun_position(t - timedelta(minutes=30), lat0, lon0)
        G = slope_irradiance(w["dir"], w["dif"], zen, az, slope, aspect, horizon, svf)
        k = np.round(w["wdir"] / (360.0 / WIND_DIRS)).astype(int) % WIND_DIRS
        f = CellForcing(T=w["T"], RH=w["RH"], P=w["P"], wind=w["wind"], sx=sx[k, cells],
                        dz_wind=w["dz_wind"], G=G, cloud=w["cloud"])
        step(state, f, pe)
        if t in frame_times:
            cls, conf, sec = rules.classify(state, pr, valid)
            frames.append(Frame(
                time=t, cls=cls.reshape(ny, nx), conf=conf.reshape(ny, nx),
                second=sec.reshape(ny, nx),
                probes={name: {**rules.explain(state, i), "class": int(cls[i]),
                               "conf": round(float(conf[i]), 2)}
                        for name, i in (probes or {}).items()}))
        if progress and h % 240 == 0:
            print(f"  {t:%Y-%m-%d %H} UTC  ({h}/{T})")
    return frames


def pick_probes(terrain, extra_lv95: dict[str, tuple[float, float]] | None = None) -> dict[str, int]:
    """Kontrollpunkte fuer die Tabelle: Nord-/Suedhang, Gipfel, Tal (+ benannte)."""
    ny, nx = terrain.shape
    z, sl, asp = terrain.elev.ravel(), terrain.slope.ravel(), terrain.aspect.ravel()
    out: dict[str, int] = {}
    e0, n0, e1, n1 = terrain.region.bounds
    res = terrain.region.res
    for name, (E, N) in (extra_lv95 or {}).items():
        j, i = int((E - e0) // res), int((n1 - N) // res)
        if 0 <= i < ny and 0 <= j < nx:
            out[name] = i * nx + j
    band = (z > 1800) & (z < 2100) & (sl > 20) & (sl < 35)
    if band.any():
        d_n = np.minimum(asp, 360 - asp)
        d_s = np.abs(asp - 180)
        idx = np.flatnonzero(band)
        out["Nordhang ~1950 m, 20-35°"] = int(idx[np.argmin(d_n[idx])])
        out["Südhang ~1950 m, 20-35°"] = int(idx[np.argmin(d_s[idx])])
    ok = sl < 35
    out[f"Höchster Punkt"] = int(np.flatnonzero(ok)[np.argmax(z[ok])])
    mid = (z > 1400) & (z < 1600) & (sl < 15)
    if mid.any():
        out["Flach ~1500 m"] = int(np.flatnonzero(mid)[0])
    return out
