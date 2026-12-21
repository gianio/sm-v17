"""Stufenmodell live: dieselbe Datei hier (Training, Prüfung) und in der App (variant_a/stufen_live.py).

Die App rechnet pro virtuellem Hang und Zeitschritt nur, was sie live hat:
    va.*  SNOWPACK-Kennwerte des Hangs (gridding.METS)
    ge.*  Höhe, Neigung, Exposition des Hangs
    kx.*  Seite (Nord/Süd/flach aus der Exposition), Monat, Stunde
    kl.*  App-Klassen ski6 / ski18 aus denselben Kennwerten
    zy.*  Verlauf der gemessenen IMIS-Oberflächentemperatur (Frost-Tau-Zyklen), aus dem Saison-Archiv der App
Nicht live: snowclass-Zustand (st.*), Geländeformen (fo.*), feines Gelände (svf, tpi, rough).

Daraus: Wahrscheinlichkeit der 5 Grobklassen (gelerntes Gradient Boosting, als JSON-Bäume, ohne scikit-learn)
und die Nachführung mit Meldungen der Umgebung (Forcing: log p + a * Evidenz).

Diese Datei nicht in nur einem der beiden Repos ändern: das Modell speichert ihre Prüfsumme (quelle_sha), die App
lädt es nur, wenn ihre Kopie gleich ist.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

VERSION = 1
FORMAT = "stufen-live/1"
LERN = ["locker_neu", "locker_kantig", "feucht", "tragfaehig", "bruechig"]
SIDES = ("north", "south", "flat")
KATEGORISCH = ("kl.ski6", "kl.ski18")

# ------------------------------------------------------------------ Merkmale


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else math.nan
    except (TypeError, ValueError):
        return math.nan


def seite(aspect, slope):
    """Nord / Süd / flach wie die Meldungen (schema.side_von)."""
    if slope is None or slope < 10 or aspect is None:
        return "flat"
    a = float(aspect) % 360
    return "north" if (a >= 270 or a < 90) else "south"


def merkmale(mets, elev, slope, aspect, month, hour, side, ski6=None, ski18=None, zy=None):
    """{name: wert} eines Hangs zu einem Zeitpunkt. ski6 / ski18: Index der App-Klasse (oder None)."""
    f = {}
    for k, v in (mets or {}).items():
        f["va." + k] = _num(v)
    sl = _num(slope)
    asp = math.radians(_num(aspect)) if aspect is not None and math.isfinite(_num(aspect)) else 0.0
    f.update({"ge.elev": _num(elev), "ge.slope": sl, "ge.east": math.sin(asp) * sl / 45,
              "ge.north": math.cos(asp) * sl / 45})
    for s in SIDES:
        f["kx.side_" + s] = 1.0 if side == s else 0.0
    if month is not None:
        f["kx.mon_sin"], f["kx.mon_cos"] = math.sin(2 * math.pi * month / 12), math.cos(2 * math.pi * month / 12)
    f["kx.hour"] = _num(hour)
    f["kl.ski6"] = float(ski6) if ski6 is not None and ski6 >= 0 else math.nan
    f["kl.ski18"] = float(ski18) if ski18 is not None and ski18 >= 0 else math.nan
    for k, v in (zy or {}).items():
        if k in ZY_NAMEN:
            f["zy." + k] = _num(v)
    return f


# ------------------------------------------------------------------ Frost-Tau-Zyklen (IMIS-Oberflächentemperatur)
# Übertragung Flachfeld -> Hang, geeicht an den IMIS-Hangstationen (snow-research-2, stufen_tss_zyklen.md)
K_HANG, C_HANG = 0.03, 1.25
SIDE_GEO = {"north": (0.0, 35.0), "south": (180.0, 35.0), "flat": (0.0, 0.0)}
LAPSE = -0.0065
ALB = 0.8
ND = 14                       # Tage Verlauf
R_MAX_M, DZ_MAX_M = 40_000.0, 800.0
# ohne Schneetemperatur-Fühler (das Archiv der App hat sie nicht): kein Gefälle in der Schneedecke
ZY_NAMEN = ("tau_h_24", "tau_h_72", "tau_jetzt_h", "h_seit_tau", "kaelte_Ks", "schmelz_J", "zyklen_3d",
            "zyklen_7d", "zyklen_14d", "tss_jetzt", "tss_min_18h", "tss_max_24h", "amp_1d", "amp_3d", "amp_7d",
            "abkuehl_3h", "tss_ta_min_24h", "klar_h_24", "reif_h_24", "reif_h_72", "hs_jetzt", "neu_24", "neu_72",
            "neu_168", "tage_seit_neu", "dist_km", "dz_m")


def sonne(th, lat, lon):
    """cos(Zenit), Azimut zur Stundenmitte; th = Stunden seit 2000-01-01 00 UTC (Stundenende)."""
    d = (np.asarray(th, float) - 0.5) / 24.0 - 0.5
    g = np.radians(357.529 + 0.98560028 * d)
    q = 280.459 + 0.98564736 * d
    lam = np.radians(q + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    eps = np.radians(23.439 - 0.00000036 * d)
    ra = np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam))
    dec = np.arcsin(np.sin(eps) * np.sin(lam))
    gmst = (18.697374558 + 24.06570982441908 * d) % 24
    ha = np.radians(gmst * 15 + lon) - ra
    la = math.radians(lat)
    cz = np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)
    az = (np.degrees(np.arctan2(-np.sin(ha), np.tan(dec) * np.cos(la) - np.sin(la) * np.cos(ha))) + 360) % 360
    return cz, az


def _klar(cz, az, aspect, slope):
    cz = np.asarray(cz, float)
    up = cz > 0.05
    am = np.where(up, 1 / np.maximum(cz, 0.05), 20)
    dni = np.where(up, 1361 * 0.7 ** (am ** 0.678), 0.0)
    dif = np.where(up, 0.1 * 1361 * cz, 0.0)
    b, a = math.radians(slope), np.radians(aspect)
    sz = np.sqrt(np.clip(1 - cz ** 2, 0, 1))
    ci = cz * math.cos(b) + sz * math.sin(b) * np.cos(np.radians(az) - a)
    return dni * np.clip(cz, 0, None) + dif, dni * np.clip(ci, 0, None) + dif * (1 + math.cos(b)) / 2


def _sw_hang(lat, lon, rswr, th, aspect, slope):
    cz, az = sonne(th, lat, lon)
    gf, gh = _klar(cz, az, aspect, slope)
    sw = np.asarray(rswr, float) / ALB
    sw = np.where(np.isfinite(sw), np.clip(sw, 0, 1.2 * gf + 50), 0.6 * gf)
    f = np.where(gf > 30, gh / np.maximum(gf, 1e-6), 1.0)
    return (1 - ALB) * sw, (1 - ALB) * sw * f


def _taupunkt(ta, rh):
    a, b = 22.46, 272.62
    g = np.log(np.clip(rh, 1, 100) / 100) + a * ta / (b + ta)
    return b * g / (a - g)


def _fuellen(a, default=0.0):
    a = np.asarray(a, float).copy()
    m = np.isnan(a)
    if m.all():
        a[:] = default
        return a
    if m.any():
        i = np.where(~m, np.arange(len(a)), 0)
        np.maximum.accumulate(i, out=i)
        a = a[i]
        first = np.argmax(~m)
        a[:first] = a[first]
    return a


def kennwerte(st, e, h0, side, k=K_HANG, c=C_HANG):
    """Kennwerte bis Index e der Stationsreihe. st: {"lat", "lon", "tss", "ta", "rh", "vw", "hs", "rswr"}
    (Arrays, stündlich, Index 0 = Stunde h0 seit 2000-01-01; °C, %, m/s, cm, W/m²). None: zu wenig Messung."""
    w = 24 * ND
    if e < w or e >= len(st["tss"]):
        return None
    sl = slice(e - w + 1, e + 1)
    idx = np.arange(e - w + 1, e + 1)
    th = idx + h0
    asp, slp = SIDE_GEO[side]
    tf = np.asarray(st["tss"][sl], float)
    if np.isfinite(tf[-72:]).sum() < 48:
        return None
    tf = _fuellen(tf)
    sf, sh = _sw_hang(st["lat"], st["lon"], np.asarray(st["rswr"], float)[idx], th, asp, slp)
    x = np.minimum(0.0, tf + c + k * (sh - sf)) if slp > 0 else np.minimum(tf, 0.0)
    ta = _fuellen(np.asarray(st["ta"][sl], float))
    rh = _fuellen(np.asarray(st["rh"][sl], float), 80.0)
    vw = _fuellen(np.asarray(st["vw"][sl], float), 2.0)
    hs = _fuellen(np.asarray(st["hs"][sl], float), 0.0)
    td = _taupunkt(ta, rh)
    tau = x >= -0.5
    f = {"tau_h_24": float(tau[-24:].sum()), "tau_h_72": float(tau[-72:].sum())}
    run = 0
    for v in tau[::-1]:
        if not v:
            break
        run += 1
    f["tau_jetzt_h"] = float(run)
    last = np.nonzero(tau)[0]
    f["h_seit_tau"] = float(len(x) - 1 - last[-1]) if len(last) else float(w)
    if len(last) and run == 0:
        nach = x[last[-1] + 1:]
        F = float(np.sum(np.clip(-nach, 0, None)) * 3600.0)
        j = last[-1]
        while j > 0 and tau[j - 1]:
            j -= 1
        E = float(np.sum(sh[j:last[-1] + 1]) * 3600.0)
    elif run > 0:
        F, E = 0.0, float(np.sum(sh[len(x) - run:]) * 3600.0)
    else:
        F, E = float(np.sum(np.clip(-x, 0, None)) * 3600.0), 0.0
    f["kaelte_Ks"], f["schmelz_J"] = F, E
    cyc, state = 0, 0
    zyk = np.zeros(len(x))
    for i, v in enumerate(x):
        if v >= -0.5:
            state = 1
        elif v < -2.0 and state == 1:
            cyc += 1
            state = 0
        zyk[i] = cyc
    f["zyklen_3d"] = float(zyk[-1] - zyk[-72])
    f["zyklen_7d"] = float(zyk[-1] - zyk[-168])
    f["zyklen_14d"] = float(zyk[-1])
    f["tss_jetzt"], f["tss_min_18h"], f["tss_max_24h"] = float(x[-1]), float(x[-18:].min()), float(x[-24:].max())
    days = x.reshape(ND, 24)
    amp = days.max(1) - days.min(1)
    f["amp_1d"], f["amp_3d"], f["amp_7d"] = float(amp[-1]), float(amp[-3:].mean()), float(amp[-7:].mean())
    f["abkuehl_3h"] = float(np.max(x[-27:-3] - x[-24:]))
    f["tss_ta_min_24h"] = float(np.min(tf[-24:] - ta[-24:]))
    f["klar_h_24"] = float(np.sum((tf[-24:] - ta[-24:]) < -5))
    reif = (tf < td) & (vw < 3.0) & ((tf - ta) < -3)
    f["reif_h_24"], f["reif_h_72"] = float(reif[-24:].sum()), float(reif[-72:].sum())
    f["hs_jetzt"] = float(hs[-1])
    for n_, key in ((24, "neu_24"), (72, "neu_72"), (168, "neu_168")):
        f[key] = float(max(0.0, hs[-1] - np.min(hs[-n_:])))
    gain = np.array([max(0.0, hs[i] - hs[max(0, i - 24)]) for i in range(len(hs))])
    neu = np.nonzero(gain >= 5)[0]
    f["tage_seit_neu"] = float((len(hs) - 1 - neu[-1]) / 24.0) if len(neu) else float(ND)
    return f


def _km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(min(1.0, a)))


class Stationen:
    """IMIS-Schneestationen mit stündlichen Reihen ab Stunde h0 (seit 2000-01-01 UTC), für zyklen()."""

    def __init__(self, stationen, h0):
        self.st = [s for s in stationen if s.get("lat") is not None and s.get("elev") is not None]
        self.h0 = int(h0)
        self._cache = {}

    def kandidaten(self, lat, lon, z):
        d = sorted((_km(lat, lon, s["lat"], s["lon"]), i) for i, s in enumerate(self.st))
        return [(dk, i) for dk, i in d[:6] if dk * 1000 <= R_MAX_M and abs(z - self.st[i]["elev"]) <= DZ_MAX_M]

    def zyklen(self, lat, lon, z, stunde, side, kand=None):
        """zy.-Kennwerte für einen Ort (Höhe z) zur Stunde `stunde` (seit 2000-01-01, Stundenende) und Seite.
        Erste Station (nach Distanz, höchstens 6, bis 40 km, ±800 m), die genug misst; None ohne."""
        for dk, i in (kand if kand is not None else self.kandidaten(lat, lon, z)):
            s = self.st[i]
            key = (i, int(stunde), side)
            if key not in self._cache:
                self._cache[key] = kennwerte(s, int(stunde) - self.h0, self.h0, side)
            f = self._cache[key]
            if f is None:
                continue
            f = dict(f)
            lap = LAPSE * (z - s["elev"])
            for k in ("tss_jetzt", "tss_min_18h", "tss_max_24h"):
                f[k] = min(0.0, f[k] + lap)
            f["dist_km"], f["dz_m"] = float(dk), float(z - s["elev"])
            return f
        return None


# ------------------------------------------------------------------ Modell (JSON-Bäume)


def exportiere(gbm, namen, info=None):
    """HistGradientBoostingClassifier (scikit-learn) -> JSON-taugliches dict (nur Bäume, keine Daten)."""
    kb, fmap = gbm._bin_mapper.make_known_categories_bitsets()
    # scikit-learn >= 1.4: kategorische Spalten werden ordinal kodiert und nach vorne gestellt
    reihenfolge, kategorien = list(range(len(namen))), {}
    pre = getattr(gbm, "_preprocessor", None)
    if pre is not None:
        iscat = np.asarray(gbm.is_categorical_, bool)
        cat_ix = [int(i) for i in np.nonzero(iscat)[0]]
        reihenfolge = cat_ix + [int(i) for i in np.nonzero(~iscat)[0]]
        enc = pre.named_transformers_["encoder"]
        for i, cats in zip(cat_ix, enc.categories_):
            kategorien[str(i)] = [float(v) for v in cats if np.isfinite(v)]
    baeume = []
    for it in gbm._predictors:
        for tp in it:
            nd = tp.nodes
            baeume.append({
                "f": nd["feature_idx"].astype(int).tolist(), "t": [float(v) for v in nd["num_threshold"]],
                "l": nd["left"].astype(int).tolist(), "r": nd["right"].astype(int).tolist(),
                "m": nd["missing_go_to_left"].astype(int).tolist(), "b": nd["is_leaf"].astype(int).tolist(),
                "v": [float(v) for v in nd["value"]], "c": nd["is_categorical"].astype(int).tolist(),
                "s": nd["bitset_idx"].astype(int).tolist(),
                "bits": tp.raw_left_cat_bitsets.astype(np.int64).tolist()})
    out = {"format": FORMAT, "version": VERSION, "namen": list(namen), "klassen": [str(c) for c in gbm.classes_],
           "n_klassen": int(gbm.n_trees_per_iteration_), "basis": [float(v) for v in np.ravel(gbm._baseline_prediction)],
           "baeume": baeume, "known": kb.astype(np.int64).tolist(), "fmap": fmap.astype(int).tolist(),
           "reihenfolge": reihenfolge, "kategorien": kategorien,
           "quelle_sha": quelle_sha()}
    out.update(info or {})
    return out


def quelle_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def lade(path, pruefen=True):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        m = json.load(fh)
    if m.get("format") != FORMAT:
        raise ValueError(f"stufen_live: unbekanntes Format {m.get('format')}")
    if pruefen and m.get("quelle_sha") != quelle_sha():
        raise ValueError("stufen_live: Modell wurde mit einer anderen Fassung dieser Datei gerechnet")
    m["_ix"] = {n: i for i, n in enumerate(m["namen"])}
    return m


def _bit(bits, row, v):
    v = int(v) & 0xFF                         # scikit-learn: uint8
    return (bits[row][v // 32] >> (v % 32)) & 1


def _baum(t, x, known, fmap):
    i = 0
    while not t["b"][i]:
        v = x[t["f"][i]]
        if v != v:                                       # NaN
            i = t["l"][i] if t["m"][i] else t["r"][i]
        elif t["c"][i]:
            if v < 0:
                i = t["l"][i] if t["m"][i] else t["r"][i]
            elif _bit(t["bits"], t["s"][i], v):
                i = t["l"][i]
            elif _bit(known, fmap[t["f"][i]], v):
                i = t["r"][i]
            else:
                i = t["l"][i] if t["m"][i] else t["r"][i]
        else:
            i = t["l"][i] if v <= t["t"][i] else t["r"][i]
    return t["v"][i]


def vektor(model, f):
    """Merkmale in der Spaltenfolge der Bäume (kategorische als Ordinal-Code, unbekannt = NaN)."""
    x = [math.nan] * len(model["namen"])
    ix = model["_ix"]
    for k, v in f.items():
        j = ix.get(k)
        if j is not None:
            x[j] = v
    kat = model.get("kategorien") or {}
    out = []
    for j in model.get("reihenfolge") or range(len(x)):
        v = x[j]
        cats = kat.get(str(j))
        if cats is not None:
            v = float(cats.index(v)) if v == v and v in cats else math.nan
        out.append(v)
    return out


def wahrscheinlichkeiten(model, f):
    """{Grobklasse: p} aus einem Merkmals-dict (merkmale())."""
    x = vektor(model, f)
    k = model["n_klassen"]
    raw = list(model["basis"])
    for n, t in enumerate(model["baeume"]):
        raw[n % k] += _baum(t, x, model["known"], model["fmap"])
    mx = max(raw)
    e = [math.exp(r - mx) for r in raw]
    s = sum(e)
    return {c: e[j] / s for j, c in enumerate(model["klassen"])}


def matrix(model, F):
    """(n, Merkmale) in der Reihenfolge model['namen'] aus einer Liste von Merkmals-dicts."""
    ix = model["_ix"]
    X = np.full((len(F), len(model["namen"])), np.nan)
    for j, f in enumerate(F):
        for k, v in f.items():
            i = ix.get(k)
            if i is not None:
                X[j, i] = v
    return X


def wahrscheinlichkeiten_matrix(model, X):
    """(n, Klassen) für viele Zeilen auf einmal (numpy); Spalten von X in der Reihenfolge model['namen'].
    Rechnet genau wie wahrscheinlichkeiten(), nur vektorisiert."""
    X = np.asarray(X, float)
    n = X.shape[0]
    cols = []
    kat = model.get("kategorien") or {}
    for j in model.get("reihenfolge") or range(X.shape[1]):
        v = X[:, j].copy()
        cats = kat.get(str(j))
        if cats is not None:
            code = np.full(n, np.nan)
            for ci, cv in enumerate(cats):
                code[v == cv] = ci
            v = code
        cols.append(v)
    Xt = np.column_stack(cols) if cols else np.zeros((n, 0))
    known = np.asarray(model["known"], np.int64)
    fmap = np.asarray(model["fmap"], np.int64)
    k = model["n_klassen"]
    raw = np.tile(np.asarray(model["basis"], float), (n, 1))
    rows = np.arange(n)
    for t_i, t in enumerate(model["baeume"]):
        f = np.asarray(t["f"]); thr = np.asarray(t["t"], float); le = np.asarray(t["l"]); ri = np.asarray(t["r"])
        ml = np.asarray(t["m"], bool); leaf = np.asarray(t["b"], bool); val = np.asarray(t["v"], float)
        cat = np.asarray(t["c"], bool); bs = np.asarray(t["s"]); bits = np.asarray(t["bits"], np.int64).reshape(-1, 8)
        node = np.zeros(n, np.int64)
        act = ~leaf[node]
        while act.any():
            a = np.nonzero(act)[0]
            nd = node[a]
            v = Xt[rows[a], f[nd]]
            miss = np.isnan(v)
            go_l = np.where(miss, ml[nd], v <= thr[nd])
            c = cat[nd] & ~miss
            if c.any():
                cc = np.nonzero(c)[0]
                vv = v[cc]
                neg = vv < 0
                vi = np.where(neg, 0, vv).astype(np.int64) & 0xFF
                inl = (bits[bs[nd[cc]], vi // 32] >> (vi % 32)) & 1
                kn = (known[fmap[f[nd[cc]]], vi // 32] >> (vi % 32)) & 1
                g = np.where(neg, ml[nd[cc]], np.where(inl == 1, True, np.where(kn == 1, False, ml[nd[cc]])))
                go_l[cc] = g
            node[a] = np.where(go_l, le[nd], ri[nd])
            act = ~leaf[node]
        raw[:, t_i % k] += val[node]
    raw -= raw.max(1, keepdims=True)
    e = np.exp(raw)
    return e / e.sum(1, keepdims=True)


# ------------------------------------------------------------------ Nachführung mit Meldungen (Forcing)
# Evidenz einer Meldung j für den Ort i:  w = exp(-d/D - dz/Z - dt/T) * (s, wenn andere Seite) * Gewicht der Quelle
# log p_neu(c) = log p(c) + a * Summe w über die Meldungen der Klasse c; Meldungen bis MAX_KM und MAX_H zurück.
FORCING_MAX_KM, FORCING_MAX_H = 30.0, 72.0


def nachfuehren(p, meldungen, ort, param):
    """p: {klasse: wahrscheinlichkeit}; meldungen: [(e, n, z, side, {klasse: anteil}, alter_h, gewicht)];
    ort: (e, n, z, side) in LV-Metern. Gibt (neues p, Evidenz-Summe)."""
    e0, n0, z0, s0 = ort
    E = {c: 0.0 for c in p}
    tot = 0.0
    for e, n, z, s, kl, dt, g in meldungen:
        if dt < 0 or dt > FORCING_MAX_H:
            continue
        d = math.hypot(e - e0, n - n0) / 1000.0
        if d > FORCING_MAX_KM:
            continue
        w = math.exp(-d / param["D"] - abs(z - z0) / param["Z"] - dt / param["T"]) * (1.0 if s == s0 else param["s"]) * g
        for c, a in kl.items():
            if c in E:
                E[c] += w * a
                tot += w * a
    lp = {c: math.log(min(1.0, max(1e-6, v))) + param["a"] * E[c] for c, v in p.items()}
    mx = max(lp.values())
    ex = {c: math.exp(v - mx) for c, v in lp.items()}
    s = sum(ex.values())
    return {c: v / s for c, v in ex.items()}, tot
