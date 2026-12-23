#!/usr/bin/env python3
"""The app's name and operator stay in identity.json; the rest of the
repository carries placeholders (identity.py)."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import identity  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    fails += not ok


words = [identity.SLUG, identity.fill("__CFSUB__"), identity.fill("__OPNAME__"), identity.fill("__OPMAIL__"), identity.fill("__OPSTREET__")]
hits = subprocess.run(["git", "grep", "-ilF", *[a for w in words for a in ("-e", w)]], cwd=ROOT, capture_output=True, text=True).stdout.split()
check("no file spells the name or the operator out", not hits, " ".join(hits[:8]))
check("the bundle id is well formed", re.fullmatch(r"[a-z]+\.[a-z]+\.app", identity.APP_ID) is not None)
left = [f for f in (ROOT / "legal").glob("*.html") if re.search(r"__[A-Za-z]+__", identity.fill(f.read_text(encoding="utf-8")))]
check("the legal pages have no unfilled placeholder", not left, str(left))
cap = (ROOT / "apple-app" / "capacitor.config.ts").read_text(encoding="utf-8")
parts = re.search(r"APP_NAME = \[(.*?)\]", cap).group(1)
check("the native config spells the same name", "".join(re.findall(r"'(.*?)'", parts)) == identity.NAME)
check("... and the same bundle id", re.search(r"APP_ID = `(.*?)`", cap).group(1).replace("${APP_NAME.toLowerCase()}", identity.SLUG) == identity.APP_ID)
sys.exit(1 if fails else 0)
