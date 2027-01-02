#!/usr/bin/env python3
"""Landform map (variant_a/landform.py): the rule on made-up ground, the
committed archive, and what an export gets of it.

    python tools/test_landform.py
"""
from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from variant_a import landform as L  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + (f"   {info}" if str(info) else ""))
    if not ok:
        fails.append(name)


try:
    import scipy  # noqa: F401
    from build_landform_map import cross_section
except ImportError:
    cross_section = None
if cross_section:
    y, x = np.mgrid[0:120, 0:120] * 10.0
    slope = 2500 - 0.6 * y                                   # falls to the south at 31 degrees
    d = np.abs(x - 600)
    for w in (20, 40):                                       # half width of a couloir, m
        g = cross_section(slope + np.clip(d - w / 2, 0, w) * 0.7)
        check(f"couloir {2 * w} m wide: a gully on its floor, open slope 200 m beside it", g[60, 60] > 0.5 and abs(g[60, 85]) < 0.1,
              f"{g[60, 60]:.2f} {g[60, 85]:.2f}")
        check("... turned over it is a ridge", cross_section(slope - np.clip(d - w / 2, 0, w) * 0.7)[60, 60] < -0.5)
    check("a plain slope is open, also across (steeper on one side)", np.abs(cross_section(slope)[20:100, 20:100]).max() < 0.01
          and np.abs(cross_section(slope - 0.3 * x)[20:100, 20:100]).max() < 0.01)
    check("ripples of 1 m are not gullies", np.abs(cross_section(slope + np.sin(x / 15))[20:100, 20:100]).max() < 0.5)
else:
    print("skip the rule on made-up ground (needs scipy, pyproj)")

v = np.array([-1, -0.6, 0, 0.3, 1, np.nan])
back = np.where(L.encode(v) > 0, (L.encode(v).astype(float) - L.ZERO) * L.STEP, np.nan)
check("bytes: rounded to a quarter, 0 = no value", np.allclose(back, [-1, -0.5, 0, 0.25, 1, np.nan], atol=0.011, equal_nan=True), str(back))

m = L.load_map()
check("the archive is there", m is not None and len(m.tiles) > 500, m and len(m.tiles))
check("without the file: None", L.load_map("/nowhere.zip") is None)
t = {}
for k in list(m.tiles)[::23]:
    t[k] = np.asarray(Image.open(io.BytesIO(m.zip.read(m.tiles[k]))))
a = np.concatenate([q[q > 0].ravel() for q in t.values()]).astype(float)
a = (a - L.ZERO) * L.STEP
check("tiles of 256 x 256 grey pixels, values -1..1", all(q.shape == (256, 256) and q.dtype == np.uint8 for q in t.values())
      and a.min() >= -1.001 and a.max() <= 1.001)
check("gullies and ridges both take a part of the mountains, neither most of them",
      0.08 < (a >= 0.5).mean() < 0.3 and 0.08 < (a <= -0.5).mean() < 0.3, f"{(a >= .5).mean():.2f} {(a <= -.5).mean():.2f}")
check("the source of the terrain is named", "swisstopo" in m.zip.read("SOURCES.txt").decode())

with tempfile.TemporaryDirectory() as td:
    keep = dict(list(m.tiles.items())[:3])
    m.tiles = keep
    n = m.unpack(Path(td) / L.MAP_DIR)
    f = sorted((Path(td) / L.MAP_DIR).rglob("*.png"))
    check("export: every zoom as a file, with the source", len(f) == n and {int(p.parts[-3]) for p in f} == set(range(L.ZMIN, L.ZMAX + 1))
          and (Path(td) / L.MAP_DIR / "SOURCES.txt").exists(), n)
    (x0, y0), name = next(iter(keep.items()))
    hi = np.asarray(Image.open(io.BytesIO(m.zip.read(name))))
    lo = np.asarray(Image.open(Path(td) / L.MAP_DIR / f"{L.ZMAX - 1}/{x0 // 2}/{y0 // 2}.png"))
    check("a parent tile shows the same ground", np.array_equal(lo[(y0 % 2) * 128:, (x0 % 2) * 128:][:128, :128], hi[1::2, 1::2]))
    i = L.pack_info(m)
    check("pack entry", i["maps"] == f"terrain/landform/{L.MAP_VERSION}/{{z}}/{{x}}/{{y}}.png" and i["tiles"] == sorted(map(list, keep)))

print("\n" + ("FAILED: " + ", ".join(fails) if fails else "LANDFORM OK"))
sys.exit(1 if fails else 0)
