#!/usr/bin/env python3
"""The Alps-wide MeteoSwiss fields: regridding, archive, packing and new snow.
Offline, on made-up cells; run from the repo root."""
import base64, datetime as dt, gzip, importlib.util, json, sys, tempfile, types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import alps_fields as af, alps_newsnow as an             # noqa: E402

# tools/ogd_alps.py needs ogd_extract only for the download
sys.modules.setdefault("ogd_extract", types.ModuleType("ogd_extract"))
sp = importlib.util.spec_from_file_location("ogd_alps", ROOT / "tools" / "ogd_alps.py")
oa = importlib.util.module_from_spec(sp); sp.loader.exec_module(oa)

fails = []
def check(n, c, d=""):
    print(f"  [{'PASS' if c else 'FAIL'}] {n}  {d}")
    if not c: fails.append(n)

lats, lons = af.grid_axes()
ny, nx = len(lats), len(lons)
rng = np.random.default_rng(0)
lat = np.concatenate([np.repeat(lats, nx), rng.uniform(43, 49, 20000)])
lon = np.concatenate([np.tile(lons, ny), rng.uniform(4, 17, 20000)])
B = oa.binner(lat, lon)
g = oa.to_grid(B, np.stack([lat, lon]))
check("every grid cell gets the cells in it", g.shape == (2, ny, nx)
      and np.abs(g[0] - lats[:, None]).max() < af.GRID_DEG / 2 and np.abs(g[1] - lons[None]).max() < af.GRID_DEG / 2)
far = (lat > 46.5) | (lon < 8)                            # a hole in the south-east
g2 = oa.to_grid(oa.binner(lat[far], lon[far]), lat[far])
check("an empty bin takes the nearest cell", np.isfinite(g2).all() and g2[-1, -1] > 46.4, f"{g2[-1, -1]:.2f}")

# a run of 12 hours: constant rain of 1 mm/h, warming, clouds as fractions
nc = len(lat)
lead = list(range(0, 13, 3)); n = len(lead)
ref = dt.datetime(2027, 1, 2, 0)
V = {"T_2M": np.stack([np.full(nc, 263.15 + h) for h in lead]), "TD_2M": np.stack([np.full(nc, 263.15 + h) for h in lead]),
     "TOT_PREC": np.stack([np.full(nc, float(h)) for h in lead]), "U_10M": np.full((n, nc), 3.0), "V_10M": np.full((n, nc), 4.0),
     "CLCL": np.full((n, nc), 1.0), "CLCM": np.full((n, nc), .4), "CLCH": np.full((n, nc), 0.0)}
times, f = oa.steps(V, lead, ref)
check("steps end at their time", times[0] == ref + dt.timedelta(hours=3) and len(times) == 4)
check("precipitation of the three hours", np.allclose(f["p"], 3.0))
check("temperature in degC, saturated air 100 %", np.isclose(f["t"][0, 0], -7.0) and np.allclose(f["rh"], 100))
check("cloud cover in percent", np.allclose(f["cl"], 100) and np.allclose(f["cm"], 40))

with tempfile.TemporaryDirectory() as d:
    d = Path(d); hs = np.full((ny, nx), 1500.0)
    G = {k: oa.to_grid(B, v) for k, v in f.items()}
    oa.save(d / "f", times, G, hs, ref)
    G6 = {k: v.copy() for k, v in G.items()}; G6["t"] += 50          # the next run, 6 h later
    t6 = [t + dt.timedelta(hours=6) for t in times]
    oa.save(d / "f", t6, G6, hs, ref + dt.timedelta(hours=6))
    with np.load(d / "f" / "arch" / "2027-01-02T09.npz") as z:
        check("the archive keeps the shorter lead", float(z["lead"]) == 3 and float(z["t"][0, 0]) > 40)
    F = af.load(d / "f")
    check("archive and newest run in one series", F["time"][0] == times[0] and F["time"][-1] == t6[-1] and len(F["time"]) == 6)
    check("archived steps are the earlier run's", abs(F["t"][0, 0, 0] + 7) < .1 and F["t"][2, 0, 0] > 40)
    (d / "f" / "arch" / "2026-12-20T00.npz").write_bytes(b"x")
    oa.save(d / "f", t6, G6, hs, ref + dt.timedelta(hours=6))
    check("old steps are dropped", not (d / "f" / "arch" / "2026-12-20T00.npz").exists())

    oa.save(d / "one", times, G, hs, ref); F = af.load(d / "one")
    t0 = ref - dt.timedelta(hours=6)
    ps = af.write(F, d, t0, ref + dt.timedelta(hours=18))
    J = {p.stem: json.loads(p.read_text()) for p in ps}
    def cube(j):
        q = np.frombuffer(gzip.decompress(base64.b64decode(j["gz"])), np.uint8).reshape(j["n"], j["ny"], j["nx"]).copy()
        for k in range(1, j["n"] if j["delta"] else 0): q[k] += q[k - 1]
        return q
    c = cube(J["alps_temp"])
    check("temperature survives the packing", np.allclose(c[2] / J["alps_temp"]["mul"] - J["alps_temp"]["off"], -7.0))
    check("missing steps are marked", (c[:2] == 255).all() and (c[6:] == 255).all() and (c[2:6] != 255).all())
    w = cube(J["alps_wind"])
    check("wind speed from its components", np.allclose(w[3] / 2.0, 5.0))
    U = J["alps_wind"]["uv"]; q = np.frombuffer(gzip.decompress(base64.b64decode(J["alps_wind"]["uv_gz"])), np.uint8)
    q = q.reshape(2, 8, U["ny"], U["nx"])
    check("wind direction on the coarse grid", (q[:, 0] == 255).all() and np.allclose(np.cumsum(q.astype(int), 1)[:, 3] % 256 / 2 - 60, np.array([3, 4])[:, None, None]))
    k = int(cube(J["alps_cloud"])[3, 0, 0]); N = J["alps_cloud"]["cloud_lv"]
    check("three cloud heights in one byte", [k // (N[1] * N[2]), k % (N[1] * N[2]) // N[2], k % N[2]] == [5, 2, 0], str(k))

    # new snow: 6 mm in 6 h at about -6 degC
    ter = an.compute_terrain_features(hs, 2000.0)
    cm, have = an.snow_from_fields(F, ter, an.load_model_params(), ref, 3)
    check("new snow per 6 h step", have.tolist() == [True, True, False] and 4 < cm[0].mean() < 12 and cm[2].max() == 0, f"{cm[0].mean():.1f} cm")
    check("no fields, no error", af.load(d / "nothing") is None and af.load(None) is None)

print("FAILED: " + ", ".join(fails) if fails else "all passed")
sys.exit(1 if fails else 0)
