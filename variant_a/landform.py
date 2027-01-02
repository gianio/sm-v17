"""The fixed landform map: is a spot in a gully, on an open slope, on a ridge?

A report from a couloir says something about other couloirs, not about the
open slope beside it (vaHiEngine, E.rep*). The map tells the two apart. It is
made once by tools/build_landform_map.py and committed as
data/landform_map.zip: grey PNG tiles of zoom 12, the same grid as the terrain
tiles of the map (about 26 m a pixel in Switzerland).

One number per pixel, -1 ridge .. 0 open slope .. +1 gully: how much higher
(+) or lower (-) the ground is on BOTH sides, across the fall line, as a slope;
25 m in 100 m counts as 1. One side up and the other down is an open slope.
Byte = 128 + 100 * number, 0 = no value.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np

from . import config

MAP_PATH = config.DATA_DIR / "landform_map.zip"
MAP_VERSION = "v1"              # in the path: the app keeps the tiles for good
MAP_DIR = f"terrain/landform/{MAP_VERSION}"
ZMIN, ZMAX = 8, 12
ZERO, STEP = 128, 0.01
LEVEL = 0.25                    # rounded to this, so the tiles stay small


def encode(v):
    """Bytes of the numbers -1..1; NaN = no value."""
    v = np.asarray(v, float)
    r = np.round(np.clip(np.nan_to_num(v), -1, 1) / LEVEL) * LEVEL
    return np.where(np.isfinite(v), np.round(r / STEP) + ZERO, 0).astype(np.uint8)


class Map:
    def __init__(self, path: Path | None = None):
        self.zip = zipfile.ZipFile(Path(path or MAP_PATH))
        self.tiles = {tuple(int(v) for v in n[:-4].split("/")[1:]): n
                      for n in self.zip.namelist() if n.startswith(f"{ZMAX}/") and n.endswith(".png")}

    def unpack(self, out_dir: Path):
        """The tiles of every zoom as files under `out_dir`, with the source
        notice. Returns their number."""
        from PIL import Image
        out_dir, low = Path(out_dir), {}

        def put(key, png):
            f = out_dir / "{}/{}/{}.png".format(*key)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(png)
        for (x, y), name in self.tiles.items():
            png = self.zip.read(name)
            put((ZMAX, x, y), png)
            t = np.asarray(Image.open(io.BytesIO(png)))
            for z in range(ZMIN, ZMAX):
                k = 2 ** (ZMAX - z)
                s, a, b = 256 // k, (y % k) * 256 // k, (x % k) * 256 // k
                low.setdefault((z, x // k, y // k), np.zeros((256, 256), np.uint8))[
                    a:a + s, b:b + s] = t[k // 2::k, k // 2::k]
        for key, t in low.items():
            b = io.BytesIO()
            Image.fromarray(t, "L").save(b, "PNG", optimize=True)
            put(key, b.getvalue())
        for name in self.zip.namelist():
            if name.endswith(".txt"):
                (out_dir / name).write_bytes(self.zip.read(name))
        return len(self.tiles) + len(low)


def pack_info(m):
    """What the app needs (pack/index.json). tiles: [x, y] of zoom 12."""
    return {"maps": f"{MAP_DIR}/{{z}}/{{x}}/{{y}}.png", "zmin": ZMIN, "zmax": ZMAX,
            "tiles": sorted(list(t) for t in m.tiles), "zero": ZERO, "step": STEP}


def load_map(path: Path | None = None):
    """The map, or None without the file (reports then keep their old reach)."""
    try:
        return Map(path)
    except (OSError, zipfile.BadZipFile):
        return None
