#!/usr/bin/env python3
"""Grid of a region outside Switzerland for the snow type model (config.REGIONS).

    VA_REGION=at python tools/make_region_grid.py            # mask + DEM
    VA_REGION=at python tools/make_region_grid.py --forest   # + forest (ESA WorldCover)

Writes variant_a/data/regions/<region>/{tile_meta.json,tile_labels.npy}
(committed: the mask) and the 250 m DEM next to the Swiss one (not
committed; the workflow builds and caches it). An existing mask is kept: delete
tile_labels.npy to draw it again, then --forest and points.json as well.

The mask: cells in the country's avalanche warning regions (EAWS), outside the
Swiss border (there the Swiss run draws). The regions end where the mountains
do, so the forelands stay empty.
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def swiss_border():
    """[(lat, lon)] -- the outline the app draws with."""
    enc = re.search(r'const CH_BORDER_ENC="([^"]+)"', (ROOT / "pipeline" / "interactive_export.py").read_text()).group(1)
    v = np.array([int(x) for x in enc.split(",")]).reshape(-1, 2).cumsum(0)
    return v / 1e4


def eaws_rings(files):
    """Outlines of a country's avalanche warning regions (EAWS, CC0)."""
    import requests
    from make_slf_regions import _rings
    out = []
    for f in files:
        r = requests.get(f"https://regions.avalanches.org/micro-regions/{f}_micro-regions.geojson.json",
                         headers={"User-Agent": "snow-regions/1.0"}, timeout=120)
        r.raise_for_status()
        for feat in r.json()["features"]:
            out += [np.array(ring, float)[:, :2] for ring in _rings(feat.get("geometry") or {})]
    return out


def mask(z, meta, files):
    from PIL import Image, ImageDraw
    from pyproj import Transformer
    cs, nr, nc = meta["cs"], meta["nr"], meta["nc"]
    top = meta["yll"] + nr * cs
    to = Transformer.from_crs(4326, 21781, always_xy=True)

    def raster(rings):
        im = Image.new("L", (nc, nr), 0)
        d = ImageDraw.Draw(im)
        for lon, lat in rings:
            e, n = to.transform(lon, lat)
            d.polygon([((x - meta["xll"]) / cs, (top - y) / cs) for x, y in zip(e, n)], fill=1)
        return np.asarray(im) > 0
    B = swiss_border()
    ch = raster([(B[:, 1], B[:, 0])])
    # Corsica and the Pyrenees are far outside the grid
    land = raster([(r[:, 0], r[:, 1]) for r in eaws_rings(files) if r[:, 0].min() > 4.9 and r[:, 1].min() > 43.4])
    return np.isfinite(z) & land & ~ch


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
        m = mask(z, meta, R["eaws"])
        np.save(f, m.astype(np.int8))
        print(f"mask: {m.sum() * 0.0625:.0f} km2")
    if a.forest:
        from PIL import Image
        from variant_a import terrain
        from variant_a.subregions import load_national_grid
        g = load_national_grid()
        fo = terrain.build_forest(g)
        np.savez_compressed(config.FOREST_FILE, forest=(np.clip(fo, 0, 1) * 255).round().astype(np.uint8))
        q = (np.round(np.clip(fo, 0, 1) * 3) * 85).astype(np.uint8)
        q[~(g.tile > 0)] = 0
        Image.fromarray(q, "L").save(config.FOREST_PNG, optimize=True)
        print(f"forest: {fo[g.tile > 0].mean():.0%} of the area")


if __name__ == "__main__":
    main()
