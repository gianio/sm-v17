"""Wind measured at the SLF stations, computed beside the model (shadow).

On 26.12.2026 the modelled wind index was near zero at every place where skiers
reported wind-pressed snow, while stations 2-6 km away had measured storm. This
index from the measured wind is stored with every report and SLF profile
comparison. It changes NOTHING that is drawn: the season history has to show
first whether it is right more often than wrong.

Index 0..1 as in wind.py (T / (T + HALF)), T = sum over the last 72 h of
(u - ut)^3 per hour, older hours fading (TAU_H). Of up to three stations within
R_KM and DZ_M of the place, the windiest counts. Two transport thresholds are
stored (mw5, mw7) so that the choice stays open.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from pathlib import Path

UT = (5, 7)               # m/s, transport threshold
TAU_H, WINDOW_H, HALF = 36.0, 72.0, 648.0
R_KM, DZ_M, N_ST = 15.0, 500.0, 3
MIN_SAMPLES = 20          # half-hour values a station needs in the window
MIN_REACH_H = 60.0        # ... and data this far back: the API keeps 7 days
SWITCH_UT, SWITCH_INDEX = 7, 0.7     # the rule under test
LOOSE = ("powder", "faceted")        # what wind would turn into "hard"


def _km(lat1, lon1, lat2, lon2):
    return math.hypot((lon2 - lon1) * 76.0, (lat2 - lat1) * 111.0)


class Stations:
    """IMIS stations and their last 7 days of wind, fetched once per cycle.
    stations: [(code, lat, lon, elev)]; series: code -> [(t naive UTC, m/s)]."""

    def __init__(self, stations=None, series=None, cache_dir: Path | None = None):
        if stations is None:
            from data_connectors import slf_stations as S
            stations = [(s.code, s.lat, s.lon, s.elevation) for s in S.get_stations()]
        self.stations = stations
        self._series = series or self._fetch
        self._cache: dict = {}
        self.cache_dir = cache_dir

    def _fetch(self, code):
        from data_connectors import slf_stations as S
        out = []
        for r in S.fetch_rows(code, 7, cache_dir=self.cache_dir):
            v = r.get("VW_30MIN_MEAN")
            if v is None:
                continue
            try:
                t = datetime.strptime(r["measure_date"][:19], "%Y-%m-%dT%H:%M:%S")
                out.append((t, float(v)))
            except (KeyError, TypeError, ValueError):
                continue
        return out

    def series(self, code):
        if code not in self._cache:
            self._cache[code] = self._series(code)
        return self._cache[code]

    def index(self, lat, lon, elev, t):
        """{"mw5": .., "mw7": ..} at a place and time, None without data."""
        near = sorted((s for s in self.stations
                       if _km(lat, lon, s[1], s[2]) < R_KM and abs(s[3] - elev) <= DZ_M),
                      key=lambda s: _km(lat, lon, s[1], s[2]))
        found = []
        for code, *_ in near:
            w = [((t - d).total_seconds() / 3600.0, v) for d, v in self.series(code)]
            w = [(a, v) for a, v in w if 0 <= a <= WINDOW_H]
            if len(w) < MIN_SAMPLES or max(a for a, _ in w) < MIN_REACH_H:
                continue
            found.append({ut: sum(max(v - ut, 0.0) ** 3 * 0.5 * math.exp(-a / TAU_H) for a, v in w)
                          for ut in UT})
            if len(found) == N_ST:
                break
        if not found:
            return None
        out = {}
        for ut in UT:
            load = max(f[ut] for f in found)
            out[f"mw{ut}"] = round(load / (load + HALF), 3)
        return out


def _apply(row):
    """The map class if the measured wind counted."""
    windy = row[f"mw{SWITCH_UT}"] >= SWITCH_INDEX and row["mod"] in LOOSE
    row["mod_wind"] = "hard" if windy else row["mod"]


def annotate(rows, stations: Stations):
    """Add mw5 / mw7 / mod_wind to comparison rows (lat, lon, elev, t, mod)."""
    n = 0
    for r in rows:
        if r.get("elev") is None:
            continue
        ix = stations.index(r["lat"], r["lon"], float(r["elev"]),
                            datetime.strptime(r["t"], "%Y-%m-%dT%H:%M"))
        if ix:
            r.update(ix)
            _apply(r)
            n += 1
    return n


def carry(new, old):
    """A later cycle no longer reaches back to the time of an old row: keep the
    wind it got then (the model class is the newer one)."""
    k = f"mw{SWITCH_UT}"
    if old and k not in new and k in old:
        new.update({f"mw{ut}": old.get(f"mw{ut}") for ut in UT})
        _apply(new)
    return new


def score(rows, key="obs"):
    """How often the rule would have changed the class, and to what end.
    better: the observer saw hard or crust; worse: loose snow."""
    rr = [r for r in rows if r.get(key) and r.get("mod_wind")]
    ch = [r for r in rr if r["mod_wind"] != r.get("mod")]
    return {"n": len(rr), "changed": len(ch),
            "better": sum(r[key] in ("hard", "crust") for r in ch),
            "worse": sum(r[key] in LOOSE for r in ch)}
