#!/usr/bin/env python3
"""Grid of a region outside Switzerland for the snow type model (config.REGIONS).

    VA_REGION=ostalpen python tools/make_region_grid.py            # mask + DEM
    VA_REGION=ostalpen python tools/make_region_grid.py --forest   # + forest (ESA WorldCover)

Writes variant_a/data/regions/<region>/{tile_meta.json,tile_labels.npy}
(committed: the mask) and the 250 m DEM next to the Swiss one (not
committed; the workflow builds and caches it).

The mask: cells inside the region's box, outside the Swiss border (there the
Swiss run draws) and within 10 km of terrain above 1800 m, so the forelands
stay empty instead of showing the nearest mountain's snow.
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
REACH_M, TOP_M = 10000.0, 1800.0


def swiss_border():
    """[(lat, lon)] -- the outline the app draws with."""
    enc = re.search(r'const CH_BORDER_ENC="([^"]+)"', (ROOT / "pipeline" / "interactive_export.py").read_text()).group(1)
    v = np.array([int(x) for x in enc.split(",")]).reshape(-1, 2).cumsum(0)
    return v / 1e4


def mask(z, meta, box):
    from PIL import Image, ImageDraw
    from pyproj import Transformer
    from scipy.ndimage import distance_transform_edt
    cs, nr, nc = meta["cs"], meta["nr"], meta["nc"]
    top = meta["yll"] + nr * cs
    to = Transformer.from_crs(4326, 21781, always_xy=True)
    B = swiss_border()
    e, n = to.transform(B[:, 1], B[:, 0])
    im = Image.new("L", (nc, nr), 0)
    ImageDraw.Draw(im).polygon([((x - meta["xll"]) / cs, (top - y) / cs) for x, y in zip(e, n)], fill=1)
    ch = np.asarray(im) > 0
    X, Y = np.meshgrid(meta["xll"] + (np.arange(nc) + .5) * cs, top - (np.arange(nr) + .5) * cs)
    lon, lat = Transformer.from_crs(21781, 4326, always_xy=True).transform(X, Y)
    near = distance_transform_edt(~(np.nan_to_num(z) > TOP_M)) * cs < REACH_M
    la0, lo0, la1, lo1 = box
    return np.isfinite(z) & ~ch & near & (lat > la0) & (lat < la1) & (lon > lo0) & (lon < lo1)


def main():
    from variant_a import config
    from variant_a.subregions import _read_dem
    import make_variant_a_dem as dem
    if not config.REGION:
        raise SystemExit("set VA_REGION")
    ap = argparse.ArgumentParser()
    ap.add_argument("--forest", action="store_true")
    a = ap.parse_args()
    R, d = config.REGIONS[config.REGION], config.SUBREGION_DIR
    d.mkdir(parents=True, exist_ok=True)
    meta = {"xll": R["xll"], "yll": R["yll"], "cs": 250.0, "nr": R["nr"], "nc": R["nc"], "tiles": {"1": R["name"]}}
    (d / "tile_meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    if not config.NATIONAL_DEM.exists():
        dem.build(config.NATIONAL_DEM, d / "tile_meta.json")
    z, _ = _read_dem(str(config.NATIONAL_DEM))
    f = d / "tile_labels.npy"
    if not f.exists():
        m = mask(z, meta, R["box"])
        np.save(f, m.astype(np.int8))
        print(f"mask: {m.sum() * 0.0625:.0f} km2")
    if a.forest:
        from PIL import Image
        from variant_a import terrain
        from variant_a.subregions import load_national_grid
        g = load_national_grid()
        fo = terrain.build_forest(g)
        np.savez_compressed(config.FOREST_FILE, forest=(np.clip(fo, 0, 1) * 255).round().astype(np.uint8))
        f100 = terrain.build_forest(g, res_m=100, oversample=4)
        rr = (np.arange(f100.shape[0]) * 100 / g.cs).astype(int).clip(0, g.nr - 1)
        cc = (np.arange(f100.shape[1]) * 100 / g.cs).astype(int).clip(0, g.nc - 1)
        q = (np.round(np.clip(f100, 0, 1) * 3) * 85).astype(np.uint8)
        q[~(g.tile[rr][:, cc] > 0)] = 0
        Image.fromarray(q, "L").save(config.FOREST_PNG, optimize=True)
        print(f"forest: {fo[g.tile > 0].mean():.0%} of the area")


if __name__ == "__main__":
    main()
