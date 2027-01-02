"""The snow type outside Switzerland (config.REGIONS, VA_REGION=at|it|fr): each
country's committed files fit each other, the halves of the app agree, and the
measured weather (INCA) is read right.

Run:  python tools/test_region_pilot.py [at|it|fr]     (all three without one)
"""
import json, os, re, subprocess, sys, tempfile
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if len(sys.argv) < 2:                        # the region is read once, at import: a process each
    ps = [subprocess.Popen([sys.executable, __file__, c]) for c in ("at", "it", "fr")]
    sys.exit(max(p.wait() for p in ps))
C = sys.argv[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
os.environ["VA_REGION"] = C
import numpy as np
from PIL import Image
from pyproj import Transformer
from variant_a import config, export, regionobs as ro
import make_region_grid as mg

fails = []
def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + f"{C}: {name}" + (f"  {detail}" if detail else ""), flush=True)
    if not ok: fails.append(name)

# ── the committed files ──
R, D = config.REGIONS[C], ROOT / "variant_a" / "data" / "regions" / C
js = (ROOT / "pipeline" / "interactive_export.py").read_text()
lab, meta = np.load(D / "tile_labels.npy"), json.loads((D / "tile_meta.json").read_text())
check("the mask has the region's grid", lab.shape == (R["nr"], R["nc"]), str(lab.shape))
check("part of the grid is masked, part is not", 0.15 < (lab > 0).mean() < 0.9, f"{(lab > 0).mean():.2f}")
fo = np.load(D / "forest_250m.npz")
check("the forest lies on the same grid", all(fo[k].shape == lab.shape for k in fo.files if fo[k].ndim == 2))
check("the app's forest picture covers it", Image.open(config.FOREST_PNG).size == (R["nc"], R["nr"])
      and config.FOREST_CS == meta["cs"], str(Image.open(config.FOREST_PNG).size))

la0, lo0, la1, lo1 = [float(x) for x in
                      re.search(r"\{k:'%s',n:'%s',b:\[([^\]]+)\]" % (C, R["name"]), js).group(1).split(",")]
rr, cc = np.nonzero(lab > 0)
lon, lat = Transformer.from_crs(21781, 4326, always_xy=True).transform(
    R["xll"] + (cc + .5) * 250, R["yll"] + (R["nr"] - rr - .5) * 250)
check("every masked cell lies in the app's box",
      lat.min() > la0 and lat.max() < la1 and lon.min() > lo0 and lon.max() < lo1,
      f"{lat.min():.2f} {lon.min():.2f} {lat.max():.2f} {lon.max():.2f}")
pts = json.loads((D / "points.json").read_text())
check("weather points: in the box, ids in order", len(pts) > 80 and all(
    la0 <= p["lat"] <= la1 and lo0 <= p["lon"] <= lo1 and p["id"] == f"w{i:03d}" for i, p in enumerate(pts)), str(len(pts)))
B = mg.swiss_border()
def inside(la, lo):
    c = False
    for (a0, o0), (a1, o1) in zip(B, np.roll(B, -1, 0)):
        if (a0 > la) != (a1 > la) and lo < (o1 - o0) * (la - a0) / (a1 - a0) + o0: c = not c
    return c
check("the border is read right (Davos in, Innsbruck out)", inside(46.8, 9.83) and not inside(47.27, 11.4))
# a point is the middle of its cells: in a bend of the border it may lie just across
deep = [p["id"] for p in pts if inside(p["lat"], p["lon"])
        and np.hypot((B[:, 0] - p["lat"]) * 111, (B[:, 1] - p["lon"]) * 76).min() > 5]
check("no weather point deep inside Switzerland", not deep, str(deep))

# ── export, deploy, app ──
ts = [datetime(2027, 1, 2) + timedelta(hours=2 * k) for k in range(4)]
runs = [{"id": f"r{i}", "wp": f"w00{i}"} for i in range(3)]
res = {r["id"]: (np.ones((4, 2)),) for r in runs}
with tempfile.TemporaryDirectory() as td:
    _, m = export.export_region(runs, res, ts, ["total_hs_cm", "powder_depth_cm"], None, out_dir=Path(td) / "o")
check("manifest: marked as a test, every frame tagged", m["test"] and m["tags"][1] == "2027-01-02T0200" and len(m["tags"]) == 4)
check("the deploy puts it where the app looks", "'/variant_a_'+R.k" in js and config.OUTPUT_DIR.name == f"variant_a_{C}"
      and "for C in at it fr" in (ROOT / ".github/workflows/deploy.yml").read_text())
check("off until somebody switches it on", "on:false" in js and "localStorage.getItem('ssm_rg')||''" in js)

# ── measured weather (INCA), without the network ──
hh = [f"2027-01-01T{h:02d}:00" for h in range(24)]
txt = "time,T2M [degree_Celsius],RR [kg m-2],lat,lon\n" + "".join(
    f"{t}+00:00,{k + i / 100},{'' if (k, i) == (1, 5) else 0.1},{47 + (k > 1) * .1},11.0\n"
    for k in range(3) for i, t in enumerate(hh))
A = ro.parse(txt, ("T2M", "RR"), 3, hh)
check("the service's table: three points, two in the same cell",
      np.allclose(A[:, 2, 0], 2 + np.arange(24) / 100) and A[3, 1, 0] == np.float32(1.03)
      and np.isnan(A[5, 1, 1]) and np.isfinite(A).sum() == 24 * 6 - 1)
try:
    ro.parse(txt, ("T2M", "RR"), 4, hh); short = False
except RuntimeError:
    short = True
check("a point missing in the answer is an error, not a shift", short)
b = ro.bridge(np.array([1., np.nan, np.nan, 4.] + [np.nan] * 30 + [5.]))
check("short gaps are bridged, long ones stay open", np.allclose(b[:4], [1, 2, 3, 4]) and np.isnan(b[10]))
noon = [ro.clear_sky(datetime(2027, m, 21, 12), 47, 11.5, 1500) for m in (1, 3, 6)]
check("clear sky at noon in January, March, June; none at night",
      350 < noon[0] < 520 and 650 < noon[1] < 850 and 900 < noon[2] < 1100
      and ro.clear_sky(datetime(2027, 1, 21, 22), 47, 11.5, 1500) == 0, str([round(x) for x in noon]))
gl = np.array([ro.clear_sky(datetime.strptime(x, ro.ISO) + timedelta(minutes=30), 47, 11.5, 1500) for x in hh])
check("full sun: no cloud; a quarter of it: full cloud, night included",
      max(ro.cloud(hh, gl, 47, 11.5, 1500)) < 1 and min(ro.cloud(hh, gl * .25, 47, 11.5, 1500)) > 99)
j = ro.join_bands({"w": {1500: {"a": 1}}}, {"w": {1500: {"a": 2, "b": 3}, 1800: {"b": 4}}})
check("bands: measured hours first, the forecast after", j == {"w": {1500: {"a": 1, "b": 3}, 1800: {"b": 4}}})

# ── stations of Météo-France, without the network ──
import gzip
from variant_a import forcing, mfobs as mf
rng, H = np.random.default_rng(1), [datetime(2027, 1, 1) + timedelta(hours=k) for k in range(24)]
sla, slo, sz = 45.5 + rng.uniform(-.15, .15, 12), 6.5 + rng.uniform(-.2, .2, 12), np.linspace(600, 2600, 12)
V = np.full((24, 12, 6), np.nan, np.float32)
V[:, :, 0], V[:, :, 1], V[:, :, 2], V[:, :, 3], V[:, :, 4] = 5 - .006 * sz, 80, 1.0, 3, 270
V[:, 4, 0] += 30                                            # a broken thermometer
for s in (0, 11):
    V[:, s, 5] = [ro.clear_sky(h, sla[s], slo[s], sz[s]) * .36 for h in H]          # J/cm2 in the hour
wp = {"lat": 45.5, "lon": 6.5, "ref_elev": 1500., "bands": [1500., 2100.]}
ta, rh, rr, ff, dd, sw, cc = mf.block(wp, sla, slo, sz, V, H, mf.clearness(sla, slo, sz, V, H))
check("stations: temperature follows the height, a broken one is left out",
      np.allclose(ta[:, 0], -4, atol=.5) and np.allclose(ta[:, 2], -7.6, atol=.5), f"{ta[0, 0]:.1f} {ta[0, 2]:.1f}")
check("stations: humidity, wind, precipitation, clear sky", abs(rh.mean() - 80) < 5 and np.allclose(ff, 3, atol=.01)
      and np.allclose(dd, 270, atol=1) and .8 < rr.mean() < 1.3 and max(cc) < 20 and sw.max() > 300)
raw = gzip.compress(("NUM_POSTE;NOM_USUEL;LAT;LON;ALTI;AAAAMMJJHH;RR1;QRR1;FF;QFF;DD;QDD;T;QT;U;QU;GLO;QGLO\n"
                     "1;A;45.1;6.1;1800;2027010105;0.4;1;2;1;180;1;-3.5;1;90;2;;\n1;A;45.1;6.1;1800;2026123105;9;1;;;;;;;;;;\n").encode())
p = mf.parse(raw, H[0], H[-1])
check("stations: the file is read, doubtful values and other days left out",
      list(p) == ["1"] and list(p["1"][3]) == ["2027010105"] and p["1"][3]["2027010105"][0] == -3.5 and np.isnan(p["1"][3]["2027010105"][1]))
g = {"time": list("abcde"), "temperature_2m": [0., None, None, 3., None], "precipitation": [0.] * 5}
check("a gap between measurement and forecast is bridged, the open end is not",
      forcing._bridge_short(g) == 2 and np.allclose(g["temperature_2m"][:4], [0, 1, 2, 3]) and g["temperature_2m"][4] is None)
print("FAILED: " + ", ".join(fails) if fails else f"{C}: all good"); sys.exit(bool(fails))
