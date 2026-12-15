"""DIE REGELENGINE: Zustand der Oberflaeche -> eine der 8 Meldeklassen.

Jede Klasse hat einen Score 0..1, gebaut aus weichen Rampen
``ramp(x, a, b)`` (0 unter a, 1 ueber b, linear dazwischen). Die Schwellen
[a, b] stehen in params.yaml unter ``rules``. Gewinnt der hoechste Score;
die Differenz zum zweiten ist die Konfidenz.

Die Logik in Worten:

    kein Schnee ............................................ Schneefrei
    Oberflaeche NASS
        >= 2 Schmelz-Gefrier-Zyklen auf tragender Basis ..... Firn
        sonst (erstes Antauen, oder durchnaesst) ............ Nassschnee
    Oberflaeche GEFROREN mit Kruste
        duenne Kruste ueber weichem Schnee .................. Bruchharsch
        dicke Kruste oder nichts Weiches darunter ........... Hart/Eis
    Oberflaeche TROCKEN, ohne Kruste
        Wind hat seit dem Neuschnee gearbeitet .............. Windgepresst
        >= ~10 cm Neuschnee, juenger als ~3 Tage ............ Frischer Powder
        sonst (gesetzter Altschnee) ......................... Kompakt/Race

Tageszeit: Der Zustand laeuft stuendlich; ausgewertet wird er zur Stunde
der Karte. Derselbe Suedhang ist so am Morgen Hart/Eis, am Mittag Firn und
am Abend Nassschnee -- ohne eigene Regel fuer die Tageszeit.
"""
from __future__ import annotations

import numpy as np

from . import classes as C
from .engine import SurfaceState, ramp


def scores(s: SurfaceState, r: dict) -> np.ndarray:
    """(8, n) Scores in der Reihenfolge von classes.CLASSES."""
    R = lambda x, key: ramp(x, *r[key])                       # noqa: E731

    has = R(s.hs, "hs_free")                  # liegt Schnee?
    wet = R(s.lwc, "wet")                     # Oberflaeche nass?
    very_wet = R(s.lwc, "very_wet")           # durchnaesst?
    dry = 1.0 - wet
    cycles = R(s.mf_cycles, "mf_cycles")      # schon Firn-Zyklen?
    crust = R(s.crust_cm, "crust")            # Kruste vorhanden?
    thick = R(s.crust_cm, "crust_thick")      # traegt sie?
    soft = R(s.soft_cm, "soft_below")         # Weiches darunter?
    new = R(s.new_cm, "new_snow")             # genug Neuschnee?
    young = 1.0 - R(s.age_h, "powder_age_h")  # noch frisch?
    wind = R(s.wind_work, "wind_work")        # windbearbeitet?

    plain = has * dry * (1.0 - crust)         # trocken, ohne Kruste
    powder_ok = new * young

    sc = np.zeros((len(C.CLASSES), s.hs.size), np.float32)
    sc[C.SNOW_FREE] = 1.0 - has
    firn_base = cycles * thick                # Zyklen UND tragende gefrorene Basis
    sc[C.WET_SNOW] = has * wet * np.maximum(1.0 - firn_base, very_wet)
    sc[C.FIRN] = has * wet * firn_base * (1.0 - very_wet)
    sc[C.BREAKABLE_CRUST] = has * dry * crust * (1.0 - thick) * soft
    sc[C.HARD_ICE] = has * dry * crust * np.maximum(thick, 1.0 - soft)
    sc[C.WIND_PRESSED] = plain * wind
    sc[C.FRESH_POWDER] = plain * powder_ok * (1.0 - wind)
    sc[C.COMPACT] = plain * (1.0 - np.maximum(powder_ok, wind))

    for key, bonus in r.get("priority", {}).items():
        sc[C.INDEX[key]] += bonus * (sc[C.INDEX[key]] > 0)
    return sc


def classify(s: SurfaceState, r: dict, valid: np.ndarray | None = None):
    """-> (Klasse uint8, Konfidenz 0..1, zweite Klasse uint8)."""
    sc = scores(s, r)
    order = np.argsort(-sc, axis=0)
    first, second = order[0], order[1]
    n = np.arange(sc.shape[1])
    conf = np.clip(sc[first, n] - sc[second, n], 0, 1)
    cls = first.astype(np.uint8)
    sec = second.astype(np.uint8)
    if valid is not None:
        cls[~valid] = C.NODATA
        sec[~valid] = C.NODATA
        conf[~valid] = 0
    return cls, conf.astype(np.float32), sec


def explain(s: SurfaceState, i: int) -> dict:
    """Die Zustandsgroessen einer Zelle -- fuer Popup, Tests und Kalibrierung."""
    return {
        "hs_cm": round(float(s.hs[i]), 1), "new_cm": round(float(s.new_cm[i]), 1),
        "soft_cm": round(float(s.soft_cm[i]), 1), "age_h": int(min(s.age_h[i], 9999)),
        "wind_work": round(float(s.wind_work[i]), 1), "lwc_mm": round(float(s.lwc[i]), 2),
        "crust_cm": round(float(s.crust_cm[i]), 1), "mf_cycles": int(s.mf_cycles[i]),
    }
