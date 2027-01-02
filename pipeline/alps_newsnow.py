"""Neuschnee fuer den ganzen Alpenraum (AT, IT, FR, DE, SI) -- nur Neuschnee.

Die eigentliche Pipeline rechnet ein Rechteck um die Schweiz mit allen Ebenen.
Ausserhalb davon zeigt die App nur den Neuschnee, und den aus diesem Modul:
dasselbe Neuschnee-Modell (compute_new_snow) wie in pipeline/interactive.py,
aber grob (ca. 3 km) und in 6-Stunden-Schritten, damit die Datei klein bleibt.

Ausgabe: <out_dir>/data/alps_ns.json
  {"v":1, "bounds":[lat_min,lon_min,lat_max,lon_max], "nx":..,"ny":..,
   "t0":"YYYY-MM-DDTHH:MM", "step_h":6, "n":..,"scale":0.5,
   "gz":"<base64 gzip uint8, n*ny*nx, Zeile 0 = Norden>"}
Ein Wert v bedeutet v*scale cm Neuschnee in diesem 6-h-Schritt.

Wetter: MeteoSchweiz ICON-CH2 auf demselben Raster (tools/ogd_alps.py, Lauf
"Alps"), 3-stuendlich; damit entstehen auch Temperatur, Wind und Wolken fuer
den Alpenraum (pipeline/alps_fields.py). Open-Meteo wird nur noch gefragt,
solange dort Stunden fehlen (die ersten Tage, oder der Lauf fiel aus).

Fehlschlaege (Open-Meteo-Limit, DEM nicht erreichbar) sind nie fatal: der
Deploy-Schritt laeuft mit continue-on-error und die App zeigt dann einfach
nur das Schweizer Rechteck.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from config.settings import OPEN_METEO_MODEL, OPEN_METEO_URL, load_model_params
from model.interpolation import idw_direction_grid, idw_grid
from model.snow_model import WeatherGrid, compute_new_snow
from model.terrain_features import compute_terrain_features
from pipeline.alps_fields import ALPS_BBOX, GRID_DEG, STEP_H as FIELD_H, load as load_fields, write as write_fields
from pipeline.interactive import (
    _elevation_on_grid, _vector_dir, _weather_points,
)

WEATHER_DEG = 0.4        # Wetterpunkte (~35 km, ~390 Punkte): 0.3 deg (~660) lief
                         # im Deploy ins 12-min-Limit (Open-Meteo-Drosselung)
STEP_H = 6
MAX_AGE_H = 36           # aelter: der MeteoSchweiz-Lauf fiel aus
SCALE = 0.5              # cm pro Einheit, uint8 -> bis 127 cm je 6 h


def snow_from_fields(F, terrain, params, t0: datetime, n: int):
    """(out, have): new snow per STEP_H step in cm from the MeteoSwiss fields,
    computed every 3 h -- the phase follows the temperature through a front --
    and which steps are complete."""
    pos = {t: i for i, t in enumerate(F["time"])}
    out = np.zeros((n,) + F["hs"].shape, np.float32)
    have = np.zeros(n, bool)
    sub = STEP_H // FIELD_H
    for k in range(n):
        idx = [pos.get(t0 + timedelta(hours=STEP_H * k + FIELD_H * (j + 1))) for j in range(sub)]
        if any(i is None for i in idx):
            continue
        have[k] = True
        for i in idx:
            if not (F["p"][i] > 0.05).any():
                continue
            # the mean of the temperature at both ends of the three hours
            j = pos.get(F["time"][i] - timedelta(hours=FIELD_H), i)
            wg = WeatherGrid(precipitation_mm=F["p"][i], snowfall_cm=np.zeros_like(F["p"][i]),
                             temperature_c_ref=0.5 * (F["t"][i] + F["t"][j]), ref_elevation=F["hs"],
                             wind_speed_ms=np.hypot(F["u"][i], F["v"][i]),
                             wind_direction_deg=(np.degrees(np.arctan2(-F["u"][i], -F["v"][i])) + 360.0) % 360.0,
                             rel_humidity_pct=F["rh"][i])
            out[k] += np.nan_to_num(compute_new_snow(terrain, wg, params)["new_snow_cm"]).clip(0)
    return out, have


def _from_open_meteo(b, terrain, params, glon, glat, t0, n, past_days, forecast_days, synthetic):
    """The same steps from ~390 Open-Meteo points (or the synthetic weather)."""
    wlats, wlons = _weather_points(b, WEATHER_DEG)
    pts = np.column_stack([wlons, wlats])
    if synthetic:
        from data_connectors.synthetic_weather import synthetic_forecast
        from pipeline.interactive import _elevation_at_points
        fc = synthetic_forecast(wlats, wlons, _elevation_at_points(wlons, wlats, True),
                                hours=(past_days + forecast_days) * 24)
    else:
        from data_connectors.open_meteo_client import OpenMeteoClient
        cl = OpenMeteoClient(OPEN_METEO_URL, model=OPEN_METEO_MODEL, pause_between_chunks_s=2.0)
        print(f"[ALPS] Open-Meteo: {len(wlats)} Punkte ...", flush=True)
        fc = cl.fetch(wlats, wlons, past_days=past_days, forecast_days=forecast_days)
    print(f"[ALPS] Wetter: {len(fc)} Punkte")

    H = min(len(f.time) for f in fc)
    prec = np.array([f.precipitation[:H] for f in fc])
    snow = np.array([f.snowfall[:H] for f in fc])
    temp = np.array([f.temperature_2m[:H] for f in fc])
    wspd = np.array([f.wind_speed_10m[:H] for f in fc])
    wdir = np.array([f.wind_direction_10m[:H] for f in fc])
    pelev = np.array([f.elevation for f in fc])
    first = datetime.strptime(str(fc[0].time[0])[:16].replace(" ", "T"), "%Y-%m-%dT%H:%M")
    if t0 is None:
        t0, n = first, H // STEP_H
    ref = idw_grid(pts, pelev, glon, glat, power=2.0)
    out = np.zeros((n,) + glon.shape, np.float32)
    have = np.zeros(n, bool)
    for k in range(n):
        h0 = int((t0 - first).total_seconds() // 3600) + k * STEP_H
        if h0 < 0 or h0 + STEP_H > H:
            continue
        have[k] = True
        sl = slice(h0, h0 + STEP_H)
        wg = WeatherGrid(
            precipitation_mm=idw_grid(pts, np.nan_to_num(prec[:, sl]).sum(axis=1), glon, glat),
            snowfall_cm=idw_grid(pts, np.nan_to_num(snow[:, sl]).sum(axis=1), glon, glat),
            temperature_c_ref=idw_grid(pts, np.nanmean(temp[:, sl], axis=1), glon, glat),
            ref_elevation=ref,
            wind_speed_ms=idw_grid(pts, np.nanmean(wspd[:, sl], axis=1), glon, glat),
            wind_direction_deg=idw_direction_grid(pts, _vector_dir(wdir[:, sl], wspd[:, sl]), glon, glat),
        )
        out[k] = np.nan_to_num(compute_new_snow(terrain, wg, params)["new_snow_cm"]).clip(0)
    return t0, out, have


def build(out_dir: Path, past_days: int = 5, forecast_days: int = 5,
          synthetic: bool = False, fields_dir=None, now: datetime | None = None) -> Path:
    params = load_model_params()
    b = ALPS_BBOX
    lons = np.arange(b["lon_min"], b["lon_max"], GRID_DEG)
    lats = np.arange(b["lat_min"], b["lat_max"], GRID_DEG)
    glon, glat = np.meshgrid(lons, lats)
    glat = glat[::-1]                      # Zeile 0 = Norden
    ny, nx = glon.shape
    print(f"[ALPS] Raster {nx} x {ny} ({GRID_DEG} deg)")

    F = None if synthetic else load_fields(fields_dir)
    now = now or datetime.utcnow()
    if F is not None and (now - F["ref"]).total_seconds() > MAX_AGE_H * 3600:
        print(f"[ALPS] MeteoSchweiz-Felder vom {F['ref']:%Y-%m-%d %H} UTC sind zu alt")
        F = None
    t0 = datetime(now.year, now.month, now.day) - timedelta(days=past_days) if F is not None else None
    n = (past_days + forecast_days + 1) * 24 // STEP_H
    if F is not None:
        write_fields(F, out_dir, t0 + timedelta(days=max(0, past_days - 3)), t0 + timedelta(hours=n * STEP_H))   # 3 days back

    print("[ALPS] DEM ...", flush=True)
    elev = _elevation_on_grid(glon, glat, synthetic)
    elev = np.where(np.isfinite(elev), elev, 0.0)   # Meer/Luecken: Tiefland
    terrain = compute_terrain_features(elev, GRID_DEG * 111320.0 * 0.7)

    src = "Open-Meteo + eigenes Neuschneemodell"
    if F is not None:
        cm, have = snow_from_fields(F, terrain, params, t0, n)
        src = "MeteoSchweiz ICON-CH2 + eigenes Neuschneemodell"
        # the days before the newest run have to be there; beyond its five days nothing is
        gap = [k for k in range(n) if not have[k] and t0 + timedelta(hours=STEP_H * k) < F["ref"]]
        if gap:
            print(f"[ALPS] {len(gap)} Schritte ohne MeteoSchweiz-Archiv -- Open-Meteo")
            try:
                _, om, ok = _from_open_meteo(b, terrain, params, glon, glat, t0, n, past_days, 1, False)
                for k in gap:
                    if ok[k]:
                        cm[k] = om[k]
            except Exception as e:                       # noqa: BLE001 -- die Vorhersage steht trotzdem
                print(f"[ALPS] Open-Meteo nicht verfuegbar ({type(e).__name__}): Vergangenheit unvollstaendig")
        last = max(k for k in range(n) if have[k]) + 1 if have.any() else n
        cm, n = cm[:last], last
    else:
        t0, cm, _ = _from_open_meteo(b, terrain, params, glon, glat, None, None, past_days, forecast_days, synthetic)
        n = len(cm)
    out = np.clip(np.round(cm / SCALE), 0, 255).astype(np.uint8)

    lat_max, lat_min = float(glat[0, 0]), float(glat[-1, 0])
    lon_min, lon_max = float(glon[0, 0]), float(glon[0, -1])
    meta = {"v": 1, "bounds": [lat_min - GRID_DEG / 2, lon_min - GRID_DEG / 2,
                               lat_max + GRID_DEG / 2, lon_max + GRID_DEG / 2],
            "nx": nx, "ny": ny, "t0": t0.strftime("%Y-%m-%dT%H:%M"), "step_h": STEP_H, "n": n,
            "scale": SCALE, "src": src,
            "gz": base64.b64encode(gzip.compress(out.tobytes(), 9)).decode()}
    path = Path(out_dir) / "data" / "alps_ns.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, separators=(",", ":")))
    print(f"[ALPS] {path} ({path.stat().st_size // 1024} KB, {n} x {STEP_H} h ab {meta['t0']})")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="dist")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--past-days", type=int, default=5)
    ap.add_argument("--forecast-days", type=int, default=5)
    ap.add_argument("--fields", default=None, help="MeteoSchweiz-Felder (tools/ogd_alps.py)")
    a = ap.parse_args()
    build(Path(a.out_dir), a.past_days, a.forecast_days, a.synthetic, a.fields)


if __name__ == "__main__":
    main()
