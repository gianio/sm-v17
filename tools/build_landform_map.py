#!/usr/bin/env python3
"""Build variant_a/data/landform_map.zip (see variant_a/landform.py).

    python tools/build_landform_map.py --dem DEM.npy [--out FILE]

--dem: heights in m, LV95 raster of 10 m, north-west corner 2'480'000 /
1'300'000, averaged from swissALTI3D (2 m); NaN or 0 where there is none.

Only changes with the terrain or the method, so it is run by hand and the
archive is committed. After a change of content raise landform.MAP_VERSION.
"""
from __future__ import annotations

import argparse
import io
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy.ndimage import (binary_dilation, distance_transform_edt, gaussian_filter, map_coordinates,
                           uniform_filter)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from variant_a import landform as L  # noqa: E402

RES, X0, Y1 = 10.0, 2480000.0, 1300000.0
SIDES = (2, 3, 5, 10, 15)       # cells to either side: 20 to 150 m, so couloirs and broad hollows
FULL = 0.25                     # both sides this steep up (down) = a clear gully (ridge)
MARGIN = 45                     # cells read around a tile
STAMP = (2027, 1, 2, 0, 0, 0)
SOURCES = """Landform map: gully, open slope or ridge.

Derived from swissALTI3D, (c) Federal Office of Topography swisstopo (open
government data, source required): https://www.swisstopo.admin.ch
"""


def cross_section(z, res=RES):
    """-1 ridge .. 0 open slope .. 1 gully, from heights z (rows from north)."""
    fine, smooth = gaussian_filter(z, 0.7), gaussian_filter(z, 4.0)     # fall line of the slope, not of a boulder
    gy, gx = np.gradient(smooth, res)
    g = np.hypot(gx, gy) + 1e-6
    di, dj = -gx / g, gy / g                                            # across the fall line
    i, j = np.indices(z.shape, np.float32)
    best = np.zeros_like(fine)
    for k in SIDES:
        a, b = (map_coordinates(fine, (i + s * k * di, j + s * k * dj), order=1, mode="nearest") - fine for s in (1, -1))
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        t = np.where(lo > 0, lo, np.where(hi < 0, hi, 0)) / (k * res)
        best = np.where(np.abs(t) > np.abs(best), t, best)
    return np.clip(best / FULL, -1, 1)


def _tile(job):
    dem, x, y = job
    Z = np.load(dem, mmap_mode="r")
    n, u = 2 ** L.ZMAX, (np.arange(256) + 0.5) / 256.0
    gx, gy = np.meshgrid((x + u) / n, (y + u) / n)
    e, nn = Transformer.from_crs(4326, 2056, always_xy=True).transform(
        gx * 360.0 - 180.0, np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * gy)))))
    r, c = (Y1 - nn) / RES - 0.5, (e - X0) / RES - 0.5
    r0, c0 = int(r.min()) - MARGIN, int(c.min()) - MARGIN
    r1, c1 = int(r.max()) + MARGIN, int(c.max()) + MARGIN
    z = np.full((r1 - r0, c1 - c0), np.nan, np.float32)
    a, b, p, q = max(r0, 0), min(r1, Z.shape[0]), max(c0, 0), min(c1, Z.shape[1])
    if a >= b or p >= q:
        return x, y, None
    z[a - r0:b - r0, p - c0:q - c0] = Z[a:b, p:q]
    bad = ~(np.nan_to_num(z) > 100)
    if bad.all():
        return x, y, None
    if bad.any():
        z = z[tuple(distance_transform_edt(bad, return_distances=False, return_indices=True))]
    # a pixel of the tile is about 26 m: the mean of 3 x 3 cells, a little up so a narrow couloir stays one
    f = np.clip(uniform_filter(cross_section(z), 3) * 1.25, -1, 1)
    f[binary_dilation(bad, iterations=5)] = np.nan
    ri, ci = np.round(r - r0).astype(int), np.round(c - c0).astype(int)
    t = L.encode(f[ri, ci])
    if not t.any():
        return x, y, None
    o = io.BytesIO()
    Image.fromarray(t, "L").save(o, "PNG", optimize=True)
    return x, y, o.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dem", required=True)
    ap.add_argument("--out", default=str(L.MAP_PATH))
    args = ap.parse_args()
    h = np.load(args.dem, mmap_mode="r")
    rows, cols = np.nonzero(np.nan_to_num(np.asarray(h[::50, ::50])) > 100)
    lon, lat = Transformer.from_crs(2056, 4326, always_xy=True).transform(X0 + cols * 50 * RES, Y1 - rows * 50 * RES)
    n = 2 ** L.ZMAX
    tx = np.floor((lon + 180.0) / 360.0 * n).astype(int)
    ty = np.floor((1.0 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2.0 * n).astype(int)
    total = 0
    with Pool() as pool, zipfile.ZipFile(args.out, "w", zipfile.ZIP_STORED) as z:
        z.writestr(zipfile.ZipInfo("SOURCES.txt", STAMP), SOURCES)
        for x, y, png in pool.imap(_tile, [(args.dem, x, y) for x, y in sorted(set(zip(tx.tolist(), ty.tolist())))]):
            if png:
                z.writestr(zipfile.ZipInfo(f"{L.ZMAX}/{x}/{y}.png", STAMP), png)
                total += 1
    print(f"{total} tiles, {Path(args.out).stat().st_size / 1e6:.1f} MB -> {args.out}")


if __name__ == "__main__":
    main()
