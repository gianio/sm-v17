"""Stufenmodell in der App: Oberflächenklasse pro Hang und Zeitschritt als Wahrscheinlichkeit (sm_*).

Gelernt in gianio/snow-research-2 (hindcast/stufen/live_pruefung.py) auf den Beobachtungen der SLF-Beobachter
(Oberfläche: locker Neuschnee, locker kantig, feucht, tragfähig, brüchig), 7 Winter, geprüft über Zeit-, Orts- und
Winter-Aufteilungen. Eingänge, alle live in dieser App vorhanden (stufen_live.py, dieselbe Datei wie im Training):

  * die SNOWPACK-Kennwerte des Hangs (gridding.METS, nach Wind und Stationskorrektur),
  * Höhe, Neigung, Exposition des Hangs; Seite, Monat, Stunde,
  * die App-Klassen ski6 / ski18 aus denselben Kennwerten,
  * Frost-Tau-Zyklen aus der gemessenen IMIS-Oberflächentemperatur (Saison-Archiv imis_archive.py, auf
    Nord-/Südhang übertragen), solange die Messung höchstens ZY_STALE_H Stunden zurückliegt.

Dazu die Nachführung mit den Meldungen der Nutzer der letzten 72 h (Forcing): log p + a * Evidenz, mit den im
Training gewählten Parametern; App-Meldungen zählen mit dem Gewicht der Quelle (0.5). Das Gerät rechnet die
Nachführung pro Pixel (pack.stufen.meldungen), die Rasterbilder hier pro 250-m-Zelle (nachfuehren_grid).

Abschalten: STUFEN=0 (dann keine sm_*), oder in config/model_params.yaml SM_MAP: 0 (sm_* werden gerechnet und
exportiert, die Karte nimmt aber die bisherigen Klassen).
"""
from __future__ import annotations

import math
import os
from datetime import datetime, timedelta

import numpy as np

from . import classify, config
from . import stufen_live as SL

ENABLED = os.environ.get("STUFEN", "1") != "0"
MODEL_PATH = config.DATA_DIR / "stufen_live.json.gz"
CLASSES = list(SL.LERN)
METS = [f"sm_{c}" for c in CLASSES]
EPOCH = datetime(2000, 1, 1)
ZY_STALE_H = 3            # so lange nach der letzten Messung gelten die Zyklen noch
CHUNK_RUNS = 400

_MODEL = None
MELDUNGEN: list = []      # [(e, n, z, side, {klasse: anteil}, stunde, gewicht)] -- LV03, Stunden seit 2000
FORCING: dict | None = None


def stunde(dt):
    """Stunden seit 2000-01-01 (UTC, naiv), Stundenende wie die IMIS-Reihen."""
    return int((dt.replace(tzinfo=None) - EPOCH).total_seconds() // 3600)


def model():
    global _MODEL, FORCING
    if _MODEL is None:
        try:
            _MODEL = SL.lade(MODEL_PATH)
        except FileNotFoundError:
            print(f"STUFEN: kein Modell ({MODEL_PATH.name}) -- sm_* bleiben 0")
            _MODEL = False
        except Exception as e:                       # noqa: BLE001
            print(f"STUFEN: Modell nicht nutzbar ({e}) -- sm_* bleiben 0")
            _MODEL = False
        if _MODEL:
            if _MODEL.get("ski6") and _MODEL["ski6"] != list(classify.SKI6_LABELS):
                print("STUFEN: ski6-Klassen der App passen nicht zum Modell -- sm_* bleiben 0")
                _MODEL = False
            elif _MODEL.get("ski18") and _MODEL["ski18"] != list(classify.SKI_LABELS):
                print("STUFEN: ski18-Klassen der App passen nicht zum Modell -- sm_* bleiben 0")
                _MODEL = False
        FORCING = (_MODEL.get("forcing") or None) if _MODEL else None
    return _MODEL or None


# ── IMIS-Archiv -> Stationsreihen ─────────────────────────────────────────

def stationen(archive):
    """imis_archive-dict -> (SL.Stationen, letzte gemessene Stunde je Station) oder (None, None)."""
    if not archive or not archive.get("stations"):
        return None, None
    fields = archive.get("fields") or []
    fi = {f: i for i, f in enumerate(fields)}
    if "TSS" not in fi:
        return None, None
    hours = set()
    parsed = {}
    for code, rec in archive["stations"].items():
        hh = {}
        for k, vals in (rec.get("h") or {}).items():
            try:
                h = stunde(datetime.strptime(k, "%Y-%m-%dT%H:00"))
            except ValueError:
                continue
            hh[h] = vals
        if hh and rec.get("lat") is not None and rec.get("elev") is not None:
            parsed[code] = (rec, hh)
            hours.update(hh)
    if not hours:
        return None, None
    h0, h1 = min(hours), max(hours)
    n = h1 - h0 + 1
    st, last = [], []
    for code, (rec, hh) in parsed.items():
        arr = {k: np.full(n, np.nan) for k in ("tss", "ta", "rh", "vw", "hs", "rswr")}
        lm = None
        for h, vals in hh.items():
            for key, f in (("tss", "TSS"), ("ta", "TA"), ("rh", "RH"), ("vw", "VW"), ("hs", "HS"), ("rswr", "RSWR")):
                j = fi.get(f)
                v = vals[j] if j is not None and j < len(vals) else None
                if v is not None:
                    arr[key][h - h0] = float(v)
            if fi["TSS"] < len(vals) and vals[fi["TSS"]] is not None:
                lm = h if lm is None or h > lm else lm
        if lm is None:
            continue
        st.append({"code": code, "lat": float(rec["lat"]), "lon": float(rec["lon"]), "elev": float(rec["elev"]), **arr})
        last.append(lm)
    if not st:
        return None, None
    return SL.Stationen(st, h0), np.array(last)


# ── Wahrscheinlichkeiten pro Hang ────────────────────────────────────────

def _ski_labels(arr, ix):
    """ski6 / ski18 je Zeitschritt eines Hangs, wie im Training (kombi._ski6 / _ski18: mit RF, ohne sm)."""
    g = lambda k: arr[:, ix[k]].astype(float) if k in ix else None  # noqa: E731
    rf = {k: arr[:, ix[k]].astype(float) for k in ix if k.startswith("rf_")} or None
    l6 = classify.classify_ski6(g("total_hs_cm"), g("powder_depth_cm"), g("crust_thick_cm"), g("surface_density"),
                                g("surface_lw"), g("soft_top_cm"), g("mf_base_cm"), g("refrozen"), g("powder_facet"),
                                g("wind_scour"), sun=g("sun_crust"), rf=rf)
    l6 = classify.old_powder_as_powder(l6, g("powder_depth_cm"))
    l18 = classify.classify_grid_metrics(
        g("total_hs_cm"), g("powder_depth_cm"), g("crust_thick_cm"), g("powder_dd"), g("powder_lw"),
        g("surface_density"), g("surface_hardness"), g("surface_lw"), g("weak_below_cm"), sh=g("sh_surface"),
        drift=g("drift_load"), scour=g("wind_scour"))
    return np.asarray(l6, int), np.asarray(l18, int)


def apply(runs, results, layer_ts, mets, archive=None, log=print):
    """sm_* in results eintragen (in place). Gibt eine Zusammenfassung zurück."""
    summ = {"used": False}
    if not ENABLED:
        return summ
    m = model()
    if m is None:
        return summ
    ix = {k: i for i, k in enumerate(mets)}
    if any(k not in ix for k in METS):
        return summ
    train_mets = [k for k in mets if not k.startswith("sm_")]
    stat, last = stationen(archive)
    th = [stunde(dt) for dt in layer_ts]
    kand = {}
    n_zy = n_rows = 0
    cnt = np.zeros(len(CLASSES))
    todo = [r for r in runs if r["id"] in results]
    for c0 in range(0, len(todo), CHUNK_RUNS):
        chunk = todo[c0:c0 + CHUNK_RUNS]
        F, where = [], []
        for r in chunk:
            arr = results[r["id"]][0]
            l6, l18 = _ski_labels(arr, ix)
            side = SL.seite(r.get("aspect"), r.get("slope"))
            kk = None
            if stat is not None:
                key = (r["wp"], int(round(r["elev"])))
                if key not in kand:
                    kand[key] = stat.kandidaten(r["lat"], r["lon"], float(r["elev"]))
                kk = kand[key]
            for f, dt in enumerate(layer_ts):
                zy = None
                if kk:
                    ok = [(d, i) for d, i in kk if th[f] <= last[i] + ZY_STALE_H]
                    if ok:      # bis ZY_STALE_H nach der letzten Messung: der Stand der letzten Messung
                        t_eff = min(th[f], max(int(last[i]) for _, i in ok))
                        zy = stat.zyklen(r["lat"], r["lon"], float(r["elev"]), t_eff, side, kand=ok)
                n_zy += zy is not None
                F.append(SL.merkmale({k: float(arr[f, ix[k]]) for k in train_mets}, r["elev"], r.get("slope"),
                                     r.get("aspect"), dt.month, dt.hour, side, int(l6[f]), int(l18[f]), zy))
                where.append((r["id"], f))
        P = SL.wahrscheinlichkeiten_matrix(m, SL.matrix(m, F))
        order = [m["klassen"].index(c) for c in CLASSES]
        np.add.at(cnt, P[:, order].argmax(1), 1)
        for (rid, f), p in zip(where, P):
            arr = results[rid][0]
            for j, k in enumerate(METS):
                arr[f, ix[k]] = p[order[j]]
        n_rows += len(F)
    summ = {"used": True, "rows": n_rows, "with_cycles": n_zy,
            # share of slope-frames per most likely class: a quick look in the run log
            "shares": {c: round(float(v) / max(1, n_rows), 3) for c, v in zip(CLASSES, cnt)},
            "stations": 0 if stat is None else len(stat.st), "forcing": FORCING}
    log(f"STUFEN: {n_rows} Hang-Zeitschritte, mit Frost-Tau-Zyklen {n_zy}")
    return summ


# ── Meldungen der Nutzer (Nachführung) ───────────────────────────────────
# Meldungsart -> Anteile der Grobklassen (snow-research-2 schema.QUELLEN: app_zone / app_typ); eine Menge
# (Kruste = tragfähig oder brüchig) teilt das Gewicht. «kein Schnee» ist keine gelernte Klasse: nicht nachgeführt.
KIND_GROB = {"powder": {"locker_neu": 1.0}, "drift": {"locker_neu": 1.0}, "wet": {"feucht": 1.0},
             "crust": {"tragfaehig": 0.5, "bruechig": 0.5}, "scoured": {"tragfaehig": 1.0}}
SUBTYPE_GROB = {"fresh_powder": "locker_neu", "compact": "tragfaehig", "firn": "feucht",
                "breakable_crust": "bruechig", "wind_pressed": "tragfaehig", "wet_snow": "feucht",
                "hard_ice": "tragfaehig"}
SIDE_CODE = {"north": 0, "south": 1, "flat": 2}


def wgs2lv03(lat, lon):
    """Wie vaHiEngine.wgs2lv03 (swisstopo-Näherung), damit Server und Gerät gleich rechnen."""
    p = (lat * 3600 - 169028.66) / 10000
    l_ = (lon * 3600 - 26782.5) / 10000
    e = 600072.37 + 211455.93 * l_ - 10938.51 * l_ * p - 0.36 * l_ * p * p - 44.54 * l_ ** 3
    n = 200147.07 + 308807.95 * p + 3745.25 * l_ * l_ + 76.63 * p * p - 194.56 * l_ * l_ * p + 119.79 * p ** 3
    return e, n


def _elev(grid, e, n):
    if grid is None:
        return None
    c = int((e - grid.xll) // grid.cs)
    r = grid.nr - 1 - int((n - grid.yll) // grid.cs)
    if 0 <= r < grid.nr and 0 <= c < grid.nc and np.isfinite(grid.elevation[r, c]):
        return float(grid.elevation[r, c])
    return None


def meldungen(fetched, grid=None):
    """(rows, likes, stale, trust) aus community.fetch -> MELDUNGEN (für Raster und Paket)."""
    global MELDUNGEN
    from . import community as C
    MELDUNGEN = []
    if not fetched or model() is None or not FORCING:
        return MELDUNGEN
    rows, likes, stale, trust = fetched
    g_app = float(FORCING.get("quelle_gewicht_app", 0.5))
    out = []
    for o in C.observations(rows, likes, stale, trust):
        kl = KIND_GROB.get(o.kind)
        if kl:
            out.append((o.lat, o.lon, o.elev, o.aspect, o.slope, kl, o.t, o.w))
    for r in rows:                                   # Meldeformular mit Schneeart (8 Klassen)
        cd = r.get("condition_data") or {}
        if cd.get("demoFit") or cd.get("activity") or cd.get("snowp"):
            continue
        gk = SUBTYPE_GROB.get(r.get("subtype"))
        ll = C.parse_geo(r.get("location"))
        t = C._ts(r.get("captured_at")) or C._ts(r.get("created_at"))
        if not gk or not ll or t is None:
            continue
        nl, ns = (likes or {}).get(r.get("id"), 0), (stale or {}).get(r.get("id"), 0)
        if ns >= 2 and ns > nl:
            continue
        asp = C.ASPECT_DEG.get(str(cd.get("exposition") or cd.get("aspect") or "").upper())
        out.append((ll[0], ll[1], C._num(r.get("elevation_m")), asp, 30.0 if asp is not None else None,
                    {gk: 1.0}, t, C.report_weight(nl, (trust or {}).get(r.get("user_id"), 0))))
    for lat, lon, z, asp, sl, kl, t, w in out:
        e, n = wgs2lv03(float(lat), float(lon))
        if z is None:
            z = _elev(grid, e, n)
        if z is None:
            continue
        MELDUNGEN.append((round(e, 1), round(n, 1), round(float(z), 1), SL.seite(asp, sl), kl,
                          stunde(t), round(float(w) * g_app, 4)))
    return MELDUNGEN


def pack_entry():
    """pack/index.json "stufen": Klassen, Parameter, Meldungen (für die Nachführung im Gerät)."""
    if not FORCING:
        return None
    return {"klassen": CLASSES, "forcing": FORCING,
            "meldungen": [[e, n, z, SIDE_CODE[s], [round(kl.get(c, 0.0), 3) for c in CLASSES], h, w]
                          for e, n, z, s, kl, h, w in MELDUNGEN]}


def nachfuehren_grid(sm, grid, valid, dt):
    """Nachführung der Raster-Wahrscheinlichkeiten (dict sm_* -> (nr, nc)) mit MELDUNGEN, wie im Gerät."""
    if not MELDUNGEN or not FORCING:
        return sm
    p = FORCING
    th = stunde(dt)
    P = np.stack([np.asarray(sm[k], float) for k in METS])
    s = P.sum(0)
    E = np.zeros_like(P)
    xs = grid.xll + (np.arange(grid.nc) + 0.5) * grid.cs
    ys = grid.yll + (grid.nr - 1 - np.arange(grid.nr) + 0.5) * grid.cs
    side = np.where(~(grid.slope >= 10), 2, np.where((grid.aspect % 360 >= 270) | (grid.aspect % 360 < 90), 0, 1))
    rad = SL.FORCING_MAX_KM * 1000.0
    any_ = False
    for e, n, z, sd, kl, h, w in MELDUNGEN:
        age = th - h
        if age < 0 or age > SL.FORCING_MAX_H:
            continue
        c0, c1 = np.searchsorted(xs, e - rad), np.searchsorted(xs, e + rad, side="right")
        r0, r1 = np.searchsorted(-ys, -(n + rad)), np.searchsorted(-ys, -(n - rad), side="right")
        if c0 >= c1 or r0 >= r1:
            continue
        dx = xs[c0:c1][None, :] - e
        dy = ys[r0:r1][:, None] - n
        d = np.hypot(dx, dy) / 1000.0
        ww = np.exp(-d / p["D"] - np.abs(grid.elevation[r0:r1, c0:c1] - z) / p["Z"] - age / p["T"]) * \
            np.where(side[r0:r1, c0:c1] == SIDE_CODE[sd], 1.0, p["s"]) * w
        ww[(d > SL.FORCING_MAX_KM) | ~np.isfinite(ww)] = 0.0
        for j, c in enumerate(CLASSES):
            a = kl.get(c, 0.0)
            if a:
                E[j, r0:r1, c0:c1] += ww * a
                any_ = True
    if not any_:
        return sm
    ok = valid & (s > 0) & (E.sum(0) > 0)
    lp = np.log(np.clip(P / np.where(s > 0, s, 1.0), 1e-6, 1.0)) + p["a"] * E
    lp -= lp.max(0, keepdims=True)
    Q = np.exp(lp)
    Q /= Q.sum(0, keepdims=True)
    out = dict(sm)
    for j, k in enumerate(METS):
        out[k] = np.where(ok, Q[j], sm[k]).astype(np.asarray(sm[k]).dtype)
    return out
