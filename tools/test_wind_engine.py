#!/usr/bin/env python3
"""The wind layer's engine (variant_a/wind_engine.py): snow on the move from
measured wind, the four states at a spot, the two fixed maps, and what the
export and the report comparison do with them. No network.

    python tools/test_wind_engine.py
"""
from __future__ import annotations

import math
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from variant_a import wind_engine as W, obs, classify, community, export, matrix  # noqa: E402
from variant_a.gridding import METS  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}  {detail}")
    if not cond:
        FAILS.append(name)


def near(a, b, tol=1e-6):
    return bool(np.all(np.abs(np.asarray(a, float) - np.asarray(b, float)) <= tol))


def test_series():
    print("snow on the move")
    h = 400
    snow = np.zeros((1, h)); snow[0, 10:20] = 3.0                      # 30 cm in ten hours
    cold = np.full((1, h), -8.0)
    wind = lambda u, a=20, b=44: W.drive(np.where((np.arange(h) >= a) & (np.arange(h) < b), u, 0.0))[None]
    calm, _t = W.series(snow, cold, wind(4.9))
    check("below 5 m/s nothing moves", calm.max() == 0 and _t.max() == 0)
    m10, t10 = W.series(snow, cold, wind(10.0))
    m20, t20 = W.series(snow, cold, wind(20.0))
    check("more wind moves more, never more than fell", 0 < m10[0, 44] < m20[0, 44] <= 30, f"{m10[0, 44]:.1f} / {m20[0, 44]:.1f} cm")
    check("the trace is a share", 0 < t10[0, 44] < t20[0, 44] <= 1.0, f"{t10[0, 44]:.2f} / {t20[0, 44]:.2f}")
    last = int(np.flatnonzero(m20[0] >= W.CM_FELT).max())                 # from here on all of it has settled
    check("it stays while that snow is loose, then fades in four days",
          near(t20[0, last], t20[0, 44], 0.02) and near(t20[0, last + 72] / t20[0, last], math.exp(-0.75), 0.02), f"{(last - 44) / 24:.0f} days")
    again = snow.copy(); again[0, 100:105] = 2.0
    _, tc = W.series(again, cold, wind(20.0))
    check("new snow covers it", tc[0, 104] < 0.6 * t20[0, 104], f"{t20[0, 104]:.2f} -> {tc[0, 104]:.2f}")
    warm, _ = W.series(snow, np.full((1, h), 0.0), wind(10.0, 32, 56))
    dry, _ = W.series(snow, cold, wind(10.0, 32, 56))
    check("snow that sat half a day near 0 degrees moves less", warm[0, 56] < 0.5 * dry[0, 56], f"{warm[0, 56]:.1f} vs {dry[0, 56]:.1f} cm")


def test_new_snow():
    print("new snow from precipitation")
    cm = W.new_snow([1.0, 1.0, 1.0, 1.0, None, 0.0], np.array([-10.0, -3.0, 0.0, 6.0, -5.0, -5.0]), np.full(6, 90.0), 2000.0)
    check("lighter when colder, none as rain, gaps are dry", cm[0] > cm[1] > cm[2] > 0 and near(cm[3:], 0, 0.001), str(cm.round(2)))
    check("around 1.2 cm per mm at -7 degrees", 1.1 < W.new_snow([1.0], np.array([-7.0]), np.array([90.0]), 2000.0)[0] < 1.4)


def test_stations():
    print("measured wind")
    t = W.load_stations()
    a = np.array(list(t.values()))
    check("the table of free-standing stations", len(t) > 100 and ("SMN", "WFJ") in t or ("IMIS", "WFJ2") in t, f"{len(t)} stations")
    check("in Switzerland, in the mountains", a[:, 0].min() > 2.48e6 and a[:, 0].max() < 2.84e6 and a[:, 1].min() > 1.07e6
          and a[:, 1].max() < 1.30e6 and a[:, 2].min() > 1000 and a[:, 2].max() < 4000 and near(a[:, 3], 0, 3.0))
    ref = np.array([[2.78e6, 1.18e6, 2500.0, W.E0]])
    q = np.full((1, 3), 200.0)
    w = W.weights([2.78e6], [1.18e6], [2500.0], ref)
    check("a free ridge station counts as it is", near(W.transport(q, w, ref, [2500.0]), 200.0))
    shel = np.array([[2.78e6, 1.18e6, 2500.0, W.E0 - 1.0]])
    check("a sheltered one is scaled up", near(W.transport(q, w, shel, [2500.0]), 200.0 * math.e, 1e-3))
    deep = np.array([[2.78e6, 1.18e6, 2500.0, W.E0 - 9.0]])
    check("... but not without limit", near(W.transport(q, w, deep, [2500.0]), 200.0 * W.FACTOR_MAX, 1e-3))
    far = W.weights([2.60e6], [1.18e6], [2500.0], ref)
    check("180 km away it says nothing", np.isnan(W.transport(q, far, ref, [2500.0])).all())
    x, y = W.direction(np.full((2, 1), 100.0), np.array([[350.0], [10.0]]), np.ones((1, 2)))
    check("350 and 10 degrees blend to north", near(x, 0, 1e-9 * y[0, 0]) and y[0, 0] > 0)


def world(u_st=15.0, u_model=3.0, gap=False):
    """Two weather points: one next to a free station, one 200 km away."""
    code = next(k for k, v in W.load_stations().items() if v[2] > 2400)
    e, n, z, _ = W.load_stations()[code]
    wps = [{"id": "near", "lat": 46.8, "lon": 9.8, "e_lv95": e + 1000.0, "n_lv95": n, "ref_elev": 2000.0, "bands": [2100.0, 2400.0]},
           {"id": "far", "lat": 46.2, "lon": 7.0, "e_lv95": e + (2e5 if e < 2.66e6 else -2e5), "n_lv95": n, "ref_elev": 2000.0, "bands": [2100.0, 2400.0]}]
    t0 = datetime(2026, 1, 10)
    hrs = [t0 + timedelta(hours=i) for i in range(24 * 10)]
    key = [t.strftime("%Y-%m-%dT%H:00") for t in hrs]
    now = t0 + timedelta(days=6)
    st = obs.Obs(code[1], 0.0, 0.0, z, code[0])
    st.s = {"vw": {k: u_st for k, t in zip(key, hrs) if t < now}, "dw": {k: 270.0 for k, t in zip(key, hrs) if t < now}}
    snow = [2.0 if 24 <= i < 44 else 0.0 for i in range(len(hrs))]                 # 40 mm on day 2
    block = {"time": key, "precipitation": list(snow), "temperature_2m": [-6.0] * len(hrs),
             "relative_humidity_2m": [85.0] * len(hrs), "wind_speed_10m": [u_model] * len(hrs),
             "wind_direction_10m": [90.0] * len(hrs)}
    if gap:
        for k in ("precipitation", "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m"):
            for i in range(0, len(hrs), 7):
                block[k][i] = None
    # the run starts from a state of day 5: its forcing knows nothing before
    i0 = 24 * 5
    wx = {k: v[i0:] for k, v in block.items()}
    ob = {k: v[:24 * 6] for k, v in block.items()}
    frames = [t0 + timedelta(days=5, hours=12), t0 + timedelta(days=6, hours=12), t0 + timedelta(days=9)]
    return wps, frames, {"near": wx, "far": wx}, [st], {"near": ob, "far": ob}


def test_bands():
    print("per weather point, band and hour")
    wps, frames, wx, st, ob = world()
    el = {w["id"]: w["bands"] for w in wps}
    v, s = W.bands(wps, el, frames, wx, st, ob)
    a, b = v[("near", 2400.0)], v[("far", 2400.0)]
    check("the measured storm moved snow", a[0, 0] > 5 and a[0, 1] > 0.3, str(a[0].round(2)))
    check("snow of days before the forcing starts counts", W.bands(wps, el, frames, wx, st, {})[0][("near", 2400.0)][0, 0] == 0)
    check("far from any station: the model's (calm) wind", b[0, 0] == 0 and b[0, 1] == 0)
    check("wind from the west where measured, from the east from the model",
          near(a[0, 2:], [0.0, 0.5], 0.02) and near(b[-1, 2:], [1.0, 0.5], 0.02), f"{a[0, 2:].round(2)} {b[-1, 2:].round(2)}")
    check("summary for the manifest", s["used"] and s["stations"] == 1 and s["bands"] == 4 and 0 < s["measured_share"] < 1, str(s))
    windy = world(u_model=15.0)
    vw, _ = W.bands(windy[0], el, windy[1], windy[2], windy[3], windy[4])
    check("a stormy forecast moves what is still loose", vw[("far", 2400.0)][-1, 0] > 1)
    g = world(gap=True)
    vg, _ = W.bands(g[0], el, g[1], g[2], g[3], g[4])
    check("gaps in the weather leave no gaps", all(np.isfinite(x).all() for x in vg.values()) and vg[("near", 2400.0)][0, 1] > 0.3)
    f = W.bands(wps, el, frames, wx, st, ob, pscale={"near": (1.3, 1.3), "far": (1.3, 1.3)})[0][("near", 2400.0)]
    check("a common precipitation factor changes nothing, only its pattern", near(f, a, 1e-3))
    check("without weather: not used", W.bands(wps, el, frames, {}, st, ob) == ({}, {"used": False}))

    runs = [r for r in matrix.matrix_runs([{**w, "tile": 1} for w in wps])]
    res = {r["id"]: (np.zeros((3, len(METS)), np.float32), None, None, None) for r in runs[1:]}      # the first run failed
    W.apply(runs, res, frames, wx, METS, wps, st, ob)
    j = [METS.index(k) for k in W.METRICS]
    band = [res[r["id"]][0][:, j] for r in runs if r["wp"] == "near" and r["elev"] == 2400.0]
    check("every slope of a band gets the same numbers", len(band) > 10 and all(near(x, a) for x in band))


def test_spot():
    print("the spot")
    W_ = dict(moved=20.0, trace=0.9, slope=30.0, dx=0.0, dy=0.5)          # wind from the west
    s = lambda **k: tuple(np.atleast_1d(v)[0] for v in W.spot(**{**W_, "exposure": 0.0, "catch": 0.0, "aspect": 0.0, **k}))
    check("a crest is stripped", s(exposure=1.0, catch=-1.2)[0] == W.STRIPPED)
    st, cm = s(exposure=0.0, catch=1.0)
    check("a hollow collects", st == W.DRIFTED and near(cm, 20.0), f"{cm:.0f} cm")
    lee, luv = s(aspect=90.0, catch=0.0), s(aspect=270.0, catch=0.0)
    check("the lee side gains, the windward side does not", lee[0] == W.DRIFTED and near(lee[1], 8.0) and luv[0] != W.DRIFTED and luv[1] == 0)
    check("open ground is pressed, a sheltered spot less", s()[0] == W.PRESSED and s(trace=0.6, exposure=-0.5)[0] == W.BLOWN)
    check("no storm, no state", s(trace=0.0, moved=0.0, exposure=1.0, catch=1.0)[0] == W.NONE)
    check("wet snow or a sun crust hides pressed snow, not a drift or a bare crest",
          s(bound=1.0)[0] == W.NONE and s(bound=1.0, catch=1.0)[0] == W.DRIFTED and s(bound=1.0, exposure=1.0, catch=-1.2)[0] == W.STRIPPED)
    check("no value on the map: from the exposure", near(s(exposure=-0.5, catch=np.nan)[1], 20 * W.CATCH_C[0], 1e-6))
    m = {k: np.array([v, v]) for k, v in dict(total_hs_cm=0, powder_depth_cm=10, surface_lw=0, sun_crust=0,
                                              wind_moved=20, wind_trace=0.9, wind_dx=0.0, wind_dy=0.5).items()}
    m["total_hs_cm"] = np.array([classify.THIN_COVER_HS - 1, 100.0])
    check("thin cover: nothing drawn", W.grid_states(m, 0.0, 0.0, 30.0, 0.0).tolist() == [W.NONE, W.PRESSED])


def test_maps():
    print("the two fixed maps")
    m = W.load_maps()
    check("archive is there, with its licence", m is not None and len(m.tiles) > 200
          and b"ODbL" in m.zip.read("LICENSE.txt"), f"{len(m.tiles)} tiles")
    (e, c) = m.at([46.8333, 46.8027, 46.95, 48.5], [9.8064, 9.8360, 7.44, 9.0])     # Weissfluh ridge, Davos, Bern, Germany
    check("a ridge is exposed, a valley is not", e[0] > 0.3 and abs(e[1]) < 0.15, str(e.round(1)))
    ef, cf = m.at(46.8733, 9.5645)                                        # closed forest near Trimmis
    s, cm = W.spot(40.0, 0.99, ef, cf, 35.0, np.arange(0.0, 360.0, 45.0), 0.5, 1.0)
    check("closed forest: sheltered, no drift in any lee", ef[0] < -4 and not s.any() and not cm.any(), f"{ef[0]:.1f} / {cf[0]:.1f}")
    check("catch only above 1300 m, nothing abroad", np.isfinite(c[0]) and np.isnan(c[2]) and e[3] == 0 and np.isnan(c[3]), str(c.round(1)))
    ex, ca = np.array([[-2.0, 0.0, 1.26, np.nan]]), np.array([[-1.5, np.nan, 0.0, 2.04]])
    e2, c2 = W.decode(W.encode(ex, ca))
    check("bytes and back", near(e2, [[-2.0, 0.0, 1.3, 0.0]], 0.051) and np.isnan(c2[0, 1]) and near(c2[0, [0, 2, 3]], [-1.5, 0.0, 2.0], 0.051))
    with tempfile.TemporaryDirectory() as td:
        n = m.unpack(Path(td))
        png = list(Path(td).rglob("*.png"))
        check("every zoom is unpacked, licence included", n == len(png) and (Path(td) / "LICENSE.txt").exists()
              and {int(p.parts[-3]) for p in png} == set(range(W.MAP_ZMIN, W.MAP_ZMAX + 1)), f"{n} tiles")
        x, y = max(m.tiles)
        z8 = np.asarray(Image.open(Path(td) / "8" / str(x >> 3) / f"{y >> 3}.png")).reshape(2, 256, 256)
        r0, c0 = (y % 8) * 32, (x % 8) * 32
        check("an overview pixel is the middle one of its block", near(z8[:, r0:r0 + 32, c0:c0 + 32], m.tile(x, y)[:, 4::8, 4::8]))
    check("no archive: no maps", W.load_maps(Path("/nonexistent.zip")) is None)
    i = W.pack_info(m)
    check("the pack index carries every constant of spot()", len(i["tiles"]) == len(m.tiles) and i["maps"].startswith("terrain/wind/")
          and (i["e0"], i["power"], i["lee"], i["cm"]) == (W.E0, W.POWER, W.LEE, W.CM_DRIFT) and len(i["catch_e"]) == len(i["catch_c"]))


def test_reports():
    print("reports against the layer")
    hit = lambda kind, k: community._model_hit(kind, None, {"total_hs_cm": 100.0, "powder_depth_cm": 5.0, "drift_load": 0.0, "wind_scour": 0.0}, k)
    check("a drift report agrees with drifted snow only", hit("drift", W.DRIFTED) and not hit("drift", W.PRESSED) and not hit("drift", W.NONE))
    check("a scoured report with blown, stripped or pressed", all(hit("scoured", k) for k in (W.BLOWN, W.STRIPPED, W.PRESSED)) and not hit("scoured", W.DRIFTED))
    check("without the maps: the plain indices", hit("drift", None) is False)
    o = community.Obs("r", "u", "drift", 46.8333, 9.8064, datetime(2026, 1, 1), 2600.0)
    m = {k: 0.0 for k in METS} | {"total_hs_cm": 100.0, "wind_moved": 30.0, "wind_trace": 0.95, "wind_dx": 0.5, "wind_dy": 1.0}
    k = community._wind_state(o, {"slope": 30.0, "aspect": 180.0}, m, W.load_maps())
    check("the state at a report's place", k in (W.BLOWN, W.STRIPPED, W.PRESSED, W.DRIFTED), classify.WIND_DE[k])


def test_names():
    print("names and colours")
    check("ids, labels and colours belong together", [classify.WIND_LABELS[i] for i in (W.BLOWN, W.STRIPPED, W.PRESSED, W.DRIFTED)]
          == ["blown", "stripped", "pressed", "drifted"] and set(classify.WIND_RGBA) == set(range(8)) and len(classify.WIND_DE) == 8)
    check("the pack carries the wind numbers", [m for m, _ in export.PACK_METS][-4:] == list(W.METRICS) and METS[-4:] == list(W.METRICS))


if __name__ == "__main__":
    for t in (test_series, test_new_snow, test_stations, test_bands, test_spot, test_maps, test_reports, test_names):
        t()
    print("\n" + ("FAILED: " + ", ".join(FAILS) if FAILS else "WIND ENGINE OK"))
    sys.exit(1 if FAILS else 0)
