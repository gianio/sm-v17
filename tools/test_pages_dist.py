#!/usr/bin/env python3
"""The slim copy of the site for Cloudflare Pages (tools/pages_dist.py)."""
import base64
import gzip
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pages_dist  # noqa: E402
from pipeline import interactive_export as ie  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}  {detail}")
    if not cond:
        FAILS.append(name)


def main():
    rng = np.random.default_rng(1)
    T, W, H = 5, 8, 6
    cube = lambda: base64.b64encode(rng.integers(0, 256, T * W * H, np.uint8).tobytes()).decode()
    blobs = {k: cube() for k in list(ie.DELTA_BLOBS) + list(ie.LAZY_BLOBS)}
    blobs["ODD"] = base64.b64encode(b"\x01\x02\x03").decode()
    meta = {"T": T, "width": W, "height": H, "note": "Schnee ü"}
    with tempfile.TemporaryDirectory() as td:
        dist, out = Path(td) / "dist", Path(td) / "pages"
        dd = dist / "data"
        dd.mkdir(parents=True)
        (dist / "index.html").write_text("app")
        names = {"gz": "snowdata-2.json.gz", "bin": "snowdata-2.bin.gz", "x": "snowdata-2.x.bin.gz",
                 "lo": "snowdata-2.lo.bin.gz", "bin2": "snowdata-2.v2.bin.gz", "lo2": "snowdata-2.v2.lo.bin.gz"}
        for n in list(names.values()) + ["snowdata-1.json.gz"]:
            (dd / n).write_bytes(b"x")
        with open(dd / names["gz"], "wb") as f:      # over the limit, as in the real build
            f.truncate(pages_dist.MAX_BYTES + 1)
        (dd / "latest.json").write_text(json.dumps(dict(names, version="2", generated="g")))
        (dd / "demo.json.gz").write_bytes(gzip.compress(json.dumps({"meta": meta, "b": blobs}).encode()))
        (dd / "demo.bin.gz").write_bytes(b"old")
        (dd / "demo-latest.json").write_text(json.dumps({"version": "demo-1", "gz": "demo.json.gz", "bin": "demo.bin.gz"}))
        before = {f.relative_to(dist): f.read_bytes()[:4096] for f in dist.rglob("*") if f.is_file()}
        ok = pages_dist.build(dist, out)
        check("the copy fits the limits", ok)
        lj = json.loads((out / "data/latest.json").read_text())
        check("latest.json names the v2 packages only", lj == {"version": "2", "generated": "g", "bin": names["bin2"], "bin2": names["bin2"],
                                                              "lo": names["lo2"], "lo2": names["lo2"], "x": names["x"]}, str(lj))
        have = {f.name for f in (out / "data").glob("snowdata-*")}
        check("exactly the named packages are left", have == {names["bin2"], names["lo2"], names["x"]}, str(have))
        dj = json.loads((out / "data/demo-latest.json").read_text())
        m, b = ie.read_bin_blob(out / "data" / dj["bin"])
        _, x = ie.read_bin_blob(out / "data" / dj["x"])
        same = m["note"] == meta["note"] and set(b) | set(x) == set(blobs)
        for k, v in blobs.items():
            raw = bytes((x if k in x else b)[k])
            if k in m["delta"]:                      # the running sum the boot loader does
                raw = (np.cumsum(np.frombuffer(raw, np.uint8).reshape(T, -1).astype(np.int64), axis=0) % 256).astype(np.uint8).tobytes()
            same = same and raw == base64.b64decode(v)
        check("the demo package carries the same data", same and m["delta"] == [k for k in ie.DELTA_BLOBS if k not in ie.LAZY_BLOBS], str(m["delta"]))
        check("no old demo files", not any((out / "data" / f).exists() for f in ("demo.json.gz", "demo.bin.gz")))
        check("404 page and cache rules are there", (out / "404.html").exists() and "/data/snowdata-*" in (out / "_headers").read_text())
        after = {f.relative_to(dist): f.read_bytes()[:4096] for f in dist.rglob("*") if f.is_file()}
        check("dist itself is unchanged", before == after)
        with open(dist / "huge.bin", "wb") as f:
            f.truncate(pages_dist.MAX_BYTES + 1)
        check("a file over 25 MiB is refused", not pages_dist.build(dist, out))
    check("the service worker lets redirects through", "resp.type==='opaqueredirect'" in ie._SERVICE_WORKER)
    print("\n" + ("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
