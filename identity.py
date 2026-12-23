#!/usr/bin/env python3
"""The app's name, ids and operator, in one place (identity.json).

Everything else in the repository carries placeholders, filled in when the
app is built:

    __APPNAME__  __appname__  __APPID__            name, lower case, bundle id
    __OPNAME__  __OPSTREET__  __OPCITY__  __OPMAIL__   the operator (legal pages)
    __CFSUB__                                      the workers.dev subdomain

    python identity.py id|name|slug          print one value (shell scripts)
    python identity.py fill FILE...          fill the placeholders in place
"""
import json
import sys
from pathlib import Path

_D = json.loads(Path(__file__).with_name("identity.json").read_text(encoding="utf-8"))
NAME = "".join(_D["name"])
SLUG = NAME.lower()
APP_ID = f"{_D['tld']}.{SLUG}.app"
TILES = SLUG + "-tiles"              # the Worker and its R2 bucket
_FILL = {"__APPNAME__": NAME, "__appname__": SLUG, "__APPID__": APP_ID,
         "__CFSUB__": "".join(_D["workers_subdomain"]),
         **{f"__OP{k.upper()}__": "".join(v) for k, v in _D["operator"].items()}}


def fill(text: str) -> str:
    for k, v in _FILL.items():
        text = text.replace(k, v)
    return text


if __name__ == "__main__":
    if sys.argv[1] == "fill":
        for f in map(Path, sys.argv[2:]):
            f.write_text(fill(f.read_text(encoding="utf-8")), encoding="utf-8")
    else:
        print({"id": APP_ID, "name": NAME, "slug": SLUG}[sys.argv[1]])
