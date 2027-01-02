#!/usr/bin/env python3
"""The site as Cloudflare Pages takes it: a slim copy of dist/.

    python tools/pages_dist.py dist dist_pages

Pages refuses files over 25 MiB and sites over 20 000 files. The packages
over the limit are the ones kept for shells that predate the lighter "v2"
package, and none of those ever loads from the new address, so the copy goes
without them:

  data/latest.json       names only the v2 packages (as "bin"/"lo" too, which
                         is what the boot loader looks for first)
  data/demo-latest.json  the demo data as a v2 package, made here from the JSON
  404.html               without one, Pages answers a missing file with the
                         start page and status 200
  _headers               the cache times GitHub Pages gives, and "for good"
                         for files whose name changes with their content

Files are hard links where possible; dist/ itself is not changed.
"""
import gzip
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import identity  # noqa: E402

MAX_FILES, MAX_BYTES = 20_000, 25 * 1024 * 1024

HEADERS = """/data/snowdata-*
  Cache-Control: public, max-age=31536000, immutable
/data/static/*
  Cache-Control: public, max-age=31536000, immutable
/data/variant_a/*
  Cache-Control: public, max-age=600
/data/variant_a_live/*
  Cache-Control: public, max-age=600
/data/variant_a_at/*
  Cache-Control: public, max-age=600
/data/variant_a_it/*
  Cache-Control: public, max-age=600
/data/variant_a_fr/*
  Cache-Control: public, max-age=600
"""
NOT_FOUND = ('<!DOCTYPE html><html lang="de"><head><meta charset="utf-8"/>'
             '<meta name="viewport" content="width=device-width, initial-scale=1"/><title>' + identity.NAME + '</title></head>'
             '<body style="font-family:system-ui,sans-serif;text-align:center;padding:20vh 20px">'
             '<h1>Seite nicht gefunden</h1><p><a href="/">Zur Schneekarte</a></p></body></html>')


def _link(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _write(path: Path, text: str):
    """Never through a hard link: that would change dist/ as well."""
    path.unlink(missing_ok=True)
    path.write_text(text, encoding="utf-8")


def slim_live(ddir: Path):
    p = ddir / "latest.json"
    lj = json.loads(p.read_text(encoding="utf-8"))
    if not lj.get("bin2"):
        return                       # no v2 package this time: the size check decides
    lj["bin"] = lj["bin2"]
    if lj.get("lo2"):
        lj["lo"] = lj["lo2"]
    for k in ("gz", "data"):
        lj.pop(k, None)
    _write(p, json.dumps(lj))
    keep = {v for v in lj.values() if isinstance(v, str)}
    for f in ddir.glob("snowdata-*"):
        if f.name not in keep:
            f.unlink()


def slim_demo(ddir: Path):
    src, p = ddir / "demo.json.gz", ddir / "demo-latest.json"
    if not (src.exists() and p.exists()):
        return
    from pipeline.interactive_export import LAZY_BLOBS, delta_blobs, write_bin_blob
    d = json.loads(gzip.decompress(src.read_bytes()))
    meta, blobs = d["meta"], d["b"]
    main, done = delta_blobs(meta, {k: v for k, v in blobs.items() if k not in LAZY_BLOBS})
    write_bin_blob(ddir / "demo.v2.bin.gz", dict(meta, delta=done), main)
    lj = {"version": json.loads(p.read_text(encoding="utf-8")).get("version", "demo"), "bin": "demo.v2.bin.gz"}
    lazy = {k: blobs[k] for k in LAZY_BLOBS if k in blobs}
    if lazy:
        write_bin_blob(ddir / "demo.x.bin.gz", {k: meta[k] for k in ("T", "width", "height")}, lazy)
        lj["x"] = "demo.x.bin.gz"
    _write(p, json.dumps(lj))
    for f in ("demo.json.gz", "demo.json", "demo.bin.gz"):
        (ddir / f).unlink(missing_ok=True)


def check(out: Path):
    files = [f for f in out.rglob("*") if f.is_file()]
    big = [f for f in files if f.stat().st_size > MAX_BYTES]
    print(f"pages: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.0f} MB, "
          f"largest {max(f.stat().st_size for f in files) / 1048576:.1f} MiB")
    if len(files) > MAX_FILES:
        print(f"::error::Cloudflare Pages takes at most {MAX_FILES} files ({len(files)})")
    for f in big:
        print(f"::error::over 25 MiB: {f.relative_to(out)} ({f.stat().st_size / 1048576:.1f} MiB)")
    return not big and len(files) <= MAX_FILES


def build(dist: Path, out: Path) -> bool:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(dist, out, copy_function=_link)
    slim_live(out / "data")
    slim_demo(out / "data")
    _write(out / "404.html", NOT_FOUND)
    _write(out / "_headers", HEADERS)
    return check(out)


if __name__ == "__main__":
    sys.exit(0 if build(Path(sys.argv[1]), Path(sys.argv[2])) else 1)
