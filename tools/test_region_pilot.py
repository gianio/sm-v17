"""The snow type pilot outside Switzerland (config.REGIONS, VA_REGION=ostalpen):
its committed files fit each other and the two halves of the app agree.

Run:  python tools/test_region_pilot.py
"""
import json, os, re, sys, tempfile
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
os.environ["VA_REGION"] = "ostalpen"
import numpy as np
from PIL import Image
from variant_a import config, export
import make_region_grid as mg

fails = []
def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))
    if not ok: fails.append(name)

R, D = config.REGIONS["ostalpen"], ROOT / "variant_a" / "data" / "regions" / "ostalpen"
lab, meta = np.load(D / "tile_labels.npy"), json.loads((D / "tile_meta.json").read_text())
check("the mask has the region's grid", lab.shape == (R["nr"], R["nc"]), str(lab.shape))
check("part of the grid is masked, part is not", 0.3 < (lab > 0).mean() < 0.9, f"{(lab > 0).mean():.2f}")
fo = np.load(D / "forest_250m.npz")
check("the forest lies on the same grid", all(fo[k].shape == lab.shape for k in fo.files if fo[k].ndim == 2))
check("the app's forest picture covers it at 100 m", Image.open(config.FOREST_PNG).size == (R["nc"] * 5 // 2, R["nr"] * 5 // 2),
      str(Image.open(config.FOREST_PNG).size))

pts = json.loads((D / "points.json").read_text())
la0, lo0, la1, lo1 = R["box"]
check("weather points: inside the box, ids in order", len(pts) > 100 and all(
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

ts = [datetime(2027, 1, 2) + timedelta(hours=2 * k) for k in range(4)]
runs = [{"id": f"r{i}", "wp": f"w00{i}"} for i in range(3)]
mets = ["total_hs_cm", "powder_depth_cm"]
res = {r["id"]: (np.ones((4, 2)),) for r in runs}
with tempfile.TemporaryDirectory() as td:
    _, m = export.export_region(runs, res, ts, mets, None, out_dir=Path(td) / "o")
js = (ROOT / "pipeline" / "interactive_export.py").read_text()
check("manifest: marked as a test, every frame tagged", m["test"] and m["tags"][1] == "2027-01-02T0200" and len(m["tags"]) == 4)
check("the app looks for it where it is written", f"const VA_RG='{config.OUTPUT_DIR.name}'" in js
      and f"dist/data/{config.OUTPUT_DIR.name}" in (ROOT / ".github/workflows/deploy.yml").read_text())
box = [float(x) for x in re.search(r"const VA_RG_BOX=\[([^\]]+)\]", js).group(1).split(",")]
check("the app's box is the region's", box == list(R["box"]), str(box))
print("FAILED: " + ", ".join(fails) if fails else "all good"); sys.exit(bool(fails))
