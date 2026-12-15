#!/usr/bin/env python3
"""Schneeklassen-Engine: jede Klasse aus einem typischen Wetterverlauf.

Eine einzelne Zelle wird Stunde fuer Stunde durch ein Szenario gefuehrt und
am Ende klassiert. Prueft die Regeln UND den Zustandsautomaten zusammen --
so, wie die Karte sie benutzt.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from snowclass import classes as C          # noqa: E402
from snowclass import rules                 # noqa: E402
from snowclass.config import load_params    # noqa: E402
from snowclass.engine import CellForcing, SurfaceState, step  # noqa: E402

P = load_params()
fails = []


def check(name, cond, detail=""):
    print(("  [PASS] " if cond else "  [FAIL] ") + name + (f"  {detail}" if detail else ""))
    if not cond:
        fails.append(name)


def hour(T, P_mm=0.0, wind=1.0, G=0.0, cloud=0.2, RH=80.0, sx=0.0):
    a = lambda v: np.array([v], np.float32)  # noqa: E731
    return CellForcing(T=a(T), RH=a(RH), P=a(P_mm), wind=a(wind), sx=a(sx),
                       dz_wind=a(0.0), G=a(G), cloud=a(cloud))


def sunny_day(h, t_day, t_night, g_noon, cloud=0.05):
    """Tagesgang: Stunde h (0..23 lokal), Sonne 8-16 Uhr."""
    frac = max(0.0, np.cos((h - 12) / 4.5 * np.pi / 2)) if 8 <= h <= 16 else 0.0
    T = t_night + (t_day - t_night) * max(0.0, np.cos((h - 14) / 12 * np.pi))
    return hour(T=T, G=g_noon * frac, cloud=cloud, RH=50)


def run(hours, s=None):
    s = s or SurfaceState.empty(1)
    for f in hours:
        step(s, f, P["engine"])
    return s


def cls(s):
    c, conf, sec = rules.classify(s, P["rules"])
    return int(c[0]), float(conf[0])


def name(i):
    return C.CLASSES[i][1] if i < len(C.CLASSES) else "-"


def base_pack():
    """80 cm Altschnee, 10 Tage alt, kalt und ruhig gesetzt."""
    s = run([hour(T=-6, P_mm=4.0, RH=95, cloud=1.0) for _ in range(48)])
    return run([hour(T=-8, cloud=0.6) for _ in range(240)], s)


print("Schneefrei")
s = run([hour(T=5) for _ in range(48)])
c, _ = cls(s)
check("ohne Schnee -> Schneefrei", c == C.SNOW_FREE, name(c))

print("\nFrischer Powder")
s = base_pack()
s = run([hour(T=-7, P_mm=1.5, RH=95, cloud=1.0, wind=2) for _ in range(24)], s)
s = run([hour(T=-9, cloud=0.1) for _ in range(10)], s)
c, conf = cls(s)
check("30 cm kalt, windstill, gestern -> Powder", c == C.FRESH_POWDER, f"{name(c)} ({conf:.2f}), neu {s.new_cm[0]:.0f} cm")
s2 = run([hour(T=-9, cloud=0.6) for _ in range(24 * 6)], s.copy())
c, _ = cls(s2)
check("... 6 Tage spaeter, kalt im Schatten -> Kompakt", c == C.COMPACT, name(c))

print("\nWindgepresst")
s = base_pack()
s = run([hour(T=-7, P_mm=1.0, RH=95, cloud=1.0, wind=4) for _ in range(12)], s)
s = run([hour(T=-10, wind=14, sx=-8, cloud=0.3) for _ in range(12)], s)
c, conf = cls(s)
check("Neuschnee + Sturm am Grat (Luv) -> Windgepresst", c == C.WIND_PRESSED, f"{name(c)} ({conf:.2f})")

print("\nBruchharsch")
s = base_pack()
s = run([hour(T=-5, P_mm=1.5, RH=95, cloud=1.0) for _ in range(20)], s)
s = run([sunny_day(h % 24, 3, -6, 650) for h in range(0, 24)], s)       # ein sonniger, milder Tag
s = run([sunny_day(h % 24, -6, -12, 0, cloud=0.1) for h in range(0, 8)], s)   # kalte Nacht
c, conf = cls(s)
check("Neuschnee, ein Sonnentag, kalte Nacht -> Bruchharsch", c == C.BREAKABLE_CRUST,
      f"{name(c)} ({conf:.2f}), Kruste {s.crust_cm[0]:.1f} cm, weich {s.soft_cm[0]:.0f} cm")

print("\nFirn (Fruehling, Suedhang)")
s = base_pack()
days = [sunny_day(h % 24, 7, -4, 800) for h in range(24 * 6)]
s = run(days, s)
s_morning = run([sunny_day(h, 7, -4, 800) for h in range(0, 8)], s.copy())
s_noon = run([sunny_day(h, 7, -4, 800) for h in range(0, 12)], s.copy())
s_eve = run([sunny_day(h, 12, 4, 800, cloud=0.6) for h in range(0, 17)], s.copy())
c_m, _ = cls(s_morning)
c_n, conf_n = cls(s_noon)
c_e, _ = cls(s_eve)
check("Morgen nach Firnzyklen -> Hart/Eis", c_m == C.HARD_ICE, f"{name(c_m)}, Zyklen {int(s_morning.mf_cycles[0])}")
check("Mittag -> Firn", c_n == C.FIRN, f"{name(c_n)} ({conf_n:.2f}), Wasser {s_noon.lwc[0]:.1f} mm")
check("warmer Nachmittag -> Nassschnee", c_e == C.WET_SNOW, f"{name(c_e)}, Wasser {s_eve.lwc[0]:.1f} mm")

print("\nRegen auf Schnee")
s = base_pack()
s = run([hour(T=4, P_mm=2.5, RH=100, cloud=1.0) for _ in range(10)], s)
c, _ = cls(s)
check("waehrend Regen -> Nassschnee", c == C.WET_SNOW, name(c))
s = run([hour(T=-8, cloud=0.1) for _ in range(30)], s)
c, _ = cls(s)
check("danach Frost -> Hart/Eis", c == C.HARD_ICE, f"{name(c)}, Kruste {s.crust_cm[0]:.1f} cm")
s = run([hour(T=-7, P_mm=1.5, RH=95, cloud=1.0) for _ in range(16)], s)
s = run([hour(T=-9, cloud=0.1) for _ in range(6)], s)
c, _ = cls(s)
check("20 cm Neuschnee begraebt die Eiskruste -> Powder", c == C.FRESH_POWDER, name(c))

print("\nRegeln direkt")
s = SurfaceState.empty(3)
s.hs[:] = 80
s.swe[:] = 200
s.lwc[:] = [0, 0, 0]
s.crust_cm[:] = [1.5, 8.0, 0]
s.soft_cm[:] = [30, 30, 2]
s.age_h[:] = [200, 200, 200]
c, conf, sec = rules.classify(s, P["rules"])
check("duenne Kruste ueber 30 cm weich -> Bruchharsch", c[0] == C.BREAKABLE_CRUST, name(c[0]))
check("8 cm Kruste -> Hart/Eis", c[1] == C.HARD_ICE, name(c[1]))
check("trocken, alt, keine Kruste -> Kompakt", c[2] == C.COMPACT, name(c[2]))
check("Konfidenz 0..1, zweite Klasse gesetzt", ((conf >= 0) & (conf <= 1)).all() and (sec < 8).all())
valid = np.array([True, False, True])
c, _, _ = rules.classify(s, P["rules"], valid)
check("ungueltige Zelle -> NODATA", c[1] == C.NODATA)

print()
if fails:
    print(f"{len(fails)} FEHLER: {fails}")
    sys.exit(1)
print("alle Tests bestanden")
