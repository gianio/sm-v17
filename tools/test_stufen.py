#!/usr/bin/env python3
"""Stufenmodell in der App (variant_a/stufen.py): Wahrscheinlichkeiten pro Hang, Frost-Tau-Zyklen aus dem
IMIS-Archiv, Meldungen der Nutzer, Kartenklasse. Mit einem kleinen Testmodell (tools/fixtures), ohne Netz.

    python tools/test_stufen.py
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from variant_a import classify, stufen, stufen_live as SL  # noqa: E402
from variant_a.gridding import METS  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(("  [PASS] " if ok else "  [FAIL] ") + name + (f"  {detail}" if detail else ""))
    if not ok:
        fails.append(name)


def fake_archive(t_end, days=16):
    """Zwei IMIS-Stationen, stündlich, Tagesgang der Oberflächentemperatur um 0 °C (taut mittags)."""
    st = {}
    for code, lat, lon, elev in (("AAA2", 46.80, 9.80, 2200.0), ("BBB2", 46.85, 9.90, 2500.0)):
        h = {}
        for i in range(days * 24):
            t = t_end - timedelta(hours=days * 24 - 1 - i)
            tss = -6 + 7 * np.sin(2 * np.pi * (t.hour - 8) / 24)
            h[t.strftime("%Y-%m-%dT%H:00")] = [round(tss + 2, 2), 70.0, 2.0, 180, 300.0 if 8 <= t.hour <= 15 else 0.0,
                                               round(min(0.0, tss), 2), 120.0]
        st[code] = {"name": code, "lat": lat, "lon": lon, "elev": elev, "h": h}
    return {"season": "2026/27", "fields": ["TA", "RH", "VW", "DW", "RSWR", "TSS", "HS"], "stations": st}


def main():
    stufen.MODEL_PATH = ROOT / "tools" / "fixtures" / "stufen_live_test.json.gz"
    stufen._MODEL = None
    m = stufen.model()
    check("Testmodell lädt (gleiche stufen_live.py wie im Training)", m is not None)
    check("Parameter der Nachführung aus dem Modell", bool(stufen.FORCING) and stufen.FORCING.get("a") == 4.0)

    # zwei Hänge, vier Zeitschritte; der letzte weit nach der letzten Messung
    t_meas = datetime(2027, 1, 20, 14)
    layer_ts = [t_meas - timedelta(hours=12), t_meas, t_meas + timedelta(hours=2), t_meas + timedelta(hours=30)]
    runs = [{"id": "w1_2100_S_38", "wp": "w1", "lat": 46.82, "lon": 9.82, "elev": 2100.0, "slope": 38.0, "aspect": 180.0},
            {"id": "w1_2100_F", "wp": "w1", "lat": 46.82, "lon": 9.82, "elev": 2100.0, "slope": 0.0, "aspect": 0.0},
            {"id": "w9_900_F", "wp": "w9", "lat": 45.90, "lon": 6.20, "elev": 900.0, "slope": 0.0, "aspect": 0.0}]
    rng = np.random.default_rng(0)
    results = {}
    for r in runs:
        a = np.zeros((len(layer_ts), len(METS)), np.float32)
        a[:, METS.index("total_hs_cm")] = 120
        a[:, METS.index("powder_depth_cm")] = rng.uniform(0, 30, len(layer_ts))
        a[:, METS.index("surface_density")] = 200
        results[r["id"]] = (a, None, None, None)
    summ = stufen.apply(runs, results, layer_ts, METS, fake_archive(t_meas), log=lambda *x: None)
    check("apply läuft", summ.get("used") and summ["rows"] == len(runs) * len(layer_ts), str(summ))
    ix = [METS.index(k) for k in stufen.METS]
    P = np.concatenate([results[r["id"]][0][:, ix] for r in runs])
    check("sm_* sind Wahrscheinlichkeiten (Summe 1)", np.allclose(P.sum(1), 1.0, atol=1e-5), f"{P.sum(1).min():.4f}")
    # Zyklen: nur bei Stationen in Reichweite und solange die Messung frisch ist (3 Zeitschritte x 2 nahe Hänge)
    check("Frost-Tau-Zyklen nur nahe Stationen und bis 3 h nach der letzten Messung", summ["with_cycles"] == 6,
          str(summ["with_cycles"]))
    st, last = stufen.stationen(fake_archive(t_meas))
    f_s = st.zyklen(46.82, 9.82, 2100.0, stufen.stunde(t_meas), "south")
    f_n = st.zyklen(46.82, 9.82, 2100.0, stufen.stunde(t_meas), "north")
    check("Südhang taut mehr als Nordhang", f_s is not None and f_n is not None and f_s["tau_h_24"] >= f_n["tau_h_24"]
          and f_s["tau_h_24"] > 0, f"{f_s and f_s['tau_h_24']} / {f_n and f_n['tau_h_24']}")

    # Meldungen der Nutzer -> Anteile der Klassen
    now = datetime(2027, 1, 20, 12)
    rows = [{"id": "r1", "user_id": "u1", "location": {"type": "Point", "coordinates": [9.8, 46.8]},
             "elevation_m": 2200, "subtype": "breakable_crust", "condition_data": {"exposition": "S"},
             "captured_at": now.strftime("%Y-%m-%dT%H:%M:%SZ")},
            {"id": "r2", "user_id": "u2", "location": {"type": "Point", "coordinates": [9.81, 46.81]},
             "elevation_m": 2300, "condition_data": {"quick": True, "exposition": "N", "powderAmountCm": 20},
             "captured_at": now.strftime("%Y-%m-%dT%H:%M:%SZ")},
            {"id": "r3", "user_id": "u3", "location": {"type": "Point", "coordinates": [9.82, 46.82]},
             "subtype": "snow_free", "condition_data": {}, "captured_at": now.strftime("%Y-%m-%dT%H:%M:%SZ")}]
    M = stufen.meldungen((rows, {}, {}, {}), None)
    kinds = sorted(tuple(sorted(x[4])) for x in M)
    check("Meldungen: Bruchharsch -> brüchig, Schnellmeldung Pulver -> locker Neuschnee, schneefrei nicht",
          kinds == [("bruechig",), ("locker_neu",)], str(kinds))
    check("Seite aus der Exposition, Gewicht der Quelle 0.5", sorted(x[3] for x in M) == ["north", "south"]
          and all(0 < x[6] <= 0.5 for x in M), str([(x[3], x[6]) for x in M]))
    pe = stufen.pack_entry()
    check("Paket: Klassen, Parameter, Meldungen", pe and pe["klassen"] == stufen.CLASSES and len(pe["meldungen"]) == 2)

    # Nachführung: eine frische Meldung «brüchig» kippt eine unsichere Zelle, weit weg nichts
    from types import SimpleNamespace
    g = SimpleNamespace(xll=760000.0, yll=180000.0, cs=250.0, nr=3, nc=200,
                        elevation=np.full((3, 200), 2200.0), slope=np.full((3, 200), 30.0),
                        aspect=np.full((3, 200), 180.0))
    sm = {k: np.full((3, 200), v, np.float32) for k, v in zip(stufen.METS, (0.3, 0.1, 0.1, 0.3, 0.2))}
    e0, n0 = g.xll + 0.5 * g.cs, g.yll + 1.5 * g.cs
    stufen.MELDUNGEN = [(e0, n0, 2200.0, "south", {"bruechig": 1.0}, stufen.stunde(now), 0.5)]
    out = stufen.nachfuehren_grid(sm, g, np.ones((3, 200), bool), now + timedelta(hours=2))
    k_near = classify.sm_class({k: v[1, 0] for k, v in out.items()})
    k_far = classify.sm_class({k: v[1, 199] for k, v in out.items()})
    check("Meldung nah: brüchig; 50 km weg: unverändert", int(k_near) == 4 and int(k_far) in (0, 3),
          f"{int(k_near)} / {int(k_far)}")
    out2 = stufen.nachfuehren_grid(sm, g, np.ones((3, 200), bool), now - timedelta(hours=1))
    check("Meldung aus der Zukunft des Zeitschritts zählt nicht",
          all(np.allclose(out2[k], sm[k]) for k in stufen.METS))

    # Kartenklasse aus dem Stufenmodell
    old = classify.SM_MAP
    classify.SM_MAP = 1.0
    lab = np.array([3, 12, 6, 1, 0, 10, 2], np.uint8)
    smv = {k: np.zeros(7) for k in stufen.METS}
    for i, c in enumerate([0, 3, 2, 1, 4, 4, 0]):
        smv[stufen.METS[c]][i] = 1.0
    got = classify.ski6_sm(lab, smv, np.full(7, 15.0), np.full(7, 100.0)).tolist()
    check("ski6 aus Stufenmodell: Pulverstufe bleibt, gesetzt bleibt, Sulz bleibt, kantig, 0/10 aus den Regeln",
          got == [3, 12, 6, 11, 0, 10, 4], str(got))
    classify.SM_MAP = old

    print("\nSTUFEN OK" if not fails else f"\nSTUFEN: {len(fails)} FAIL")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
