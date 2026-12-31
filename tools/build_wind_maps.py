#!/usr/bin/env python3
"""Build variant_a/data/wind_maps.zip, the two fixed maps of the wind layer.

    python tools/build_wind_maps.py --exposure E.npy --catch catch.png --mask shade.png
                                    [--forest FILE] [--out FILE]

Inputs, the first two on the same LV95 raster of 50 m (north-west corner
2'480'000 / 1'300'000), made in the repository snow-research-2, folder
hindcast/wind:

  --exposure  float array: how much harder or softer the wind blows there
              than on average ground (gelaende.py, from the Copernicus DEM)
  --catch     muster_50m.png, 8 bit, value = (byte - 20) * 0.1, 0 = none:
              what the shape of the ground does with drifting snow, learnt
              from airborne snow depth maps (muster.py)
  --mask      terrain/shade.png of an export: only the model area is kept
              (255 = outside), three cells more
  --forest    the app's own forest raster (default). Closed forest counts as
              sheltered ground: the wind neither takes snow there nor brings
              any. That is physics first: field reports back it up between
              1700 and 2100 m (after windy days an uneven surface in 27 % of
              the cases in the open, 19 % in patchy and 10 % in closed forest;
              on calm days 9, 6 and 2 %), but between 1300 and 1700 m they show
              no difference. Patchy forest keeps the values of its terrain:
              people ski the clearings.

They only change with the terrain or the method, so this is run by hand and
the archive is committed. After a change of content raise MAPS_VERSION in
variant_a/wind_engine.py: the app keeps the tiles of a version for good.
"""
from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy.ndimage import binary_dilation, map_coordinates

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from variant_a import wind_engine as W  # noqa: E402

X0, Y1, CELL = 2480000.0, 1300000.0, 50.0
MASK_XLL, MASK_YLL, MASK_CS = 480000.0, 70000.0, 250.0      # LV03, variant_a/subregions.py
FOREST_CS = 100.0                                           # the same corner, 0..255 = share of forest
CLOSED = 0.9
SHELTER_E, SHELTER_C = -4.9, -W.LEE                         # no trace, and no drift in any lee
SOURCES = """Wind maps of snowmapper: exposure (upper half of a tile) and catch (lower half).

Made available under the Open Database License (ODbL) 1.0,
https://opendatacommons.org/licenses/odbl/1-0/

Derived from
- Snow depth mapping by airplane photogrammetry (2017 - ongoing), EnviDat,
  https://doi.org/10.16904/envidat.418 (ODbL). Changed: averaged to 50 m;
  effect of height, slope, sun and lee removed; mean of 10 winters; carried
  over to the rest of the country by the shape of the terrain
- swissALTI3D: Federal Office of Topography swisstopo (open government data,
  source required)
- Copernicus DEM GLO-30: (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space
  GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA;
  all rights reserved
- ESA WorldCover (closed forest): (c) ESA WorldCover project 2021 / contains
  modified Copernicus Sentinel data (2021) processed by ESA WorldCover
  consortium, CC BY 4.0
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--exposure", "--catch", "--mask"):
        ap.add_argument(a, required=True)
    ap.add_argument("--forest", default=str(W.config.DATA_DIR / "forest_100m.png"))
    ap.add_argument("--out", default=str(W.MAPS_PATH))
    args = ap.parse_args()
    Image.MAX_IMAGE_PIXELS = None
    exposure = np.load(args.exposure, mmap_mode="r")
    raw = np.asarray(Image.open(args.catch))
    if exposure.shape != raw.shape:
        raise SystemExit(f"rasters differ: {exposure.shape} and {raw.shape}")
    has = (raw > 0).astype(np.float32)
    catch = np.where(raw > 0, (raw.astype(np.float32) - 20.0) * 0.1, 0.0)
    inside = binary_dilation(np.asarray(Image.open(args.mask)) != 255, iterations=3)
    nr, nc = inside.shape
    forest = np.asarray(Image.open(args.forest), np.float32) / 255.0
    if forest.shape != (nr * MASK_CS / FOREST_CS, nc * MASK_CS / FOREST_CS):
        raise SystemExit(f"forest raster {forest.shape} does not cover the mask {inside.shape}")

    n = 2 ** W.MAP_ZMAX
    rows, cols = np.nonzero(inside)
    lon, lat = Transformer.from_crs(21781, 4326, always_xy=True).transform(
        MASK_XLL + (cols + 0.5) * MASK_CS, MASK_YLL + (nr - 1 - rows + 0.5) * MASK_CS)
    tx = np.floor((lon + 180.0) / 360.0 * n).astype(int)
    ty = np.floor((1.0 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2.0 * n).astype(int)
    to95 = Transformer.from_crs(4326, 2056, always_xy=True)
    to03 = Transformer.from_crs(4326, 21781, always_xy=True)
    u = (np.arange(256) + 0.5) / 256.0
    total = 0
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_STORED) as z:
        z.writestr(zipfile.ZipInfo("LICENSE.txt", (2026, 12, 31, 0, 0, 0)), SOURCES)
        for x, y in sorted(set(zip(tx.tolist(), ty.tolist()))):
            gx, gy = np.meshgrid((x + u) / n, (y + u) / n)
            lon, lat = gx * 360.0 - 180.0, np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * gy))))
            e, nn = to03.transform(lon, lat)
            c = np.floor((e - MASK_XLL) / MASK_CS).astype(int)
            r = np.floor((MASK_YLL + nr * MASK_CS - nn) / MASK_CS).astype(int)
            ok = (c >= 0) & (r >= 0) & (c < nc) & (r < nr)
            ok[ok] = inside[r[ok], c[ok]]
            if not ok.any():
                continue
            closed = map_coordinates(forest, [(MASK_YLL + nr * MASK_CS - nn) / FOREST_CS - 0.5,
                                              (e - MASK_XLL) / FOREST_CS - 0.5], order=1, mode="nearest") >= CLOSED
            e, nn = to95.transform(lon, lat)
            q = np.stack([(Y1 - nn) / CELL - 0.5, (e - X0) / CELL - 0.5])
            r0, c0 = (max(0, int(v.min()) - 2) for v in q)
            win = (slice(r0, int(q[0].max()) + 4), slice(c0, int(q[1].max()) + 4))
            q -= np.array([r0, c0])[:, None, None]
            at = lambda a: map_coordinates(np.asarray(a[win], np.float32), q, order=1, mode="nearest")
            share = at(has)                              # cells without a value do not count
            t = W.encode(np.where(ok, np.where(closed, SHELTER_E, at(exposure)), np.nan),
                         np.where(ok & closed, SHELTER_C,
                                  np.where(ok & (share > 0.5), at(catch) / np.maximum(share, 1e-6), np.nan)))
            b = io.BytesIO()
            Image.fromarray(t.reshape(512, 256), "L").save(b, "PNG", optimize=True)
            z.writestr(zipfile.ZipInfo(f"{W.MAP_ZMAX}/{x}/{y}.png", (2026, 12, 31, 0, 0, 0)), b.getvalue())
            total += 1
    print(f"{total} tiles, {Path(args.out).stat().st_size / 1e6:.1f} MB -> {args.out}")


if __name__ == "__main__":
    main()
