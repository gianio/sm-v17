"""Zustand der Schneeoberflaeche pro Zelle, Stunde fuer Stunde.

Bewusst KEIN Schneedeckenmodell: verfolgt wird nur, was das Skifahren an
der Oberflaeche bestimmt. Alle Groessen sind 1D-Arrays ueber die Zellen.

    hs          Schneehoehe [cm]
    swe         Wasserwert [mm]
    new_cm      lockerer Neuschnee an der Oberflaeche [cm] (setzt sich,
                wird vom Wind gepresst, von Schmelze/Regen verbraucht)
    soft_cm     weicher, trockener Schnee unter der Oberflaeche [cm]
                (bleibt unter einer Kruste liegen -> Bruchharsch)
    age_h       Stunden seit dem letzten Schneefall
    since_cm    Neuschnee seit der letzten Kruste/Nassphase [cm]
                (>= surface_reset_cm: Kruste begraben, neue Oberflaeche)
    wind_work   Windarbeit seit dem letzten Neuschnee [(m/s ueber Schwelle)*h]
    lwc         fluessiges Wasser in der Oberflaeche [mm]
    wet_depth   wie tief die aktuelle Nassphase reicht [cm]
    wet_phase   Oberflaeche ist seit dem letzten Gefrieren nass geworden
    crust_cm    Dicke der wiedergefrorenen Kruste an der Oberflaeche [cm]
    mf_cycles   Schmelz-Gefrier-Zyklen seit der Oberflaeche begraben wurde
    rained      Regen seit dem letzten Gefrieren
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np


def ramp(x, a, b):
    return np.clip((x - a) / (b - a), 0.0, 1.0)


def wet_bulb(T, RH):
    """Feuchtkugeltemperatur nach Stull (2011)."""
    RH = np.clip(RH, 5, 100)
    return (T * np.arctan(0.151977 * np.sqrt(RH + 8.313659)) + np.arctan(T + RH)
            - np.arctan(RH - 1.676331) + 0.00391838 * RH ** 1.5 * np.arctan(0.023101 * RH)
            - 4.686035)


@dataclass
class SurfaceState:
    hs: np.ndarray
    swe: np.ndarray
    new_cm: np.ndarray
    soft_cm: np.ndarray
    age_h: np.ndarray
    since_cm: np.ndarray
    wind_work: np.ndarray
    lwc: np.ndarray
    wet_depth: np.ndarray
    wet_phase: np.ndarray
    crust_cm: np.ndarray
    mf_cycles: np.ndarray
    rained: np.ndarray

    @classmethod
    def empty(cls, n: int) -> "SurfaceState":
        z = lambda: np.zeros(n, np.float32)          # noqa: E731
        s = cls(**{f.name: z() for f in fields(cls)})
        s.age_h[:] = 9999
        s.wet_phase = np.zeros(n, bool)
        s.rained = np.zeros(n, bool)
        return s

    def copy(self) -> "SurfaceState":
        return SurfaceState(**{f.name: getattr(self, f.name).copy() for f in fields(self)})


@dataclass
class CellForcing:
    """Wetter + Gelaende einer Stunde, schon auf die Zellen gebracht."""
    T: np.ndarray        # Lufttemperatur degC
    RH: np.ndarray       # %
    P: np.ndarray        # Niederschlag mm/h
    wind: np.ndarray     # m/s am Wetterpunkt (10 m)
    sx: np.ndarray       # Winstral Sx fuer die aktuelle Windrichtung (Grad)
    dz_wind: np.ndarray  # Hoehe ueber dem Wetterpunkt (m), fuer die Windzunahme
    G: np.ndarray        # Globalstrahlung auf dem Hang W/m2
    cloud: np.ndarray    # 0..1


def step(s: SurfaceState, f: CellForcing, p: dict) -> dict:
    """Eine Stunde vorwaerts. Gibt Diagnosegroessen der Stunde zurueck."""
    # --- Niederschlag: Phase ueber die Feuchtkugeltemperatur -------------
    Tw = wet_bulb(f.T, f.RH)
    snow_frac = 1.0 - ramp(Tw, p["snow_t_all"], p["rain_t_all"])
    snow_mm = f.P * snow_frac
    rain_mm = f.P - snow_mm

    # --- Wind an der Zelle: Hoehe und Luv/Lee ----------------------------
    exposure = np.clip(-f.sx / 10.0, -1, 1)                  # +1 Luv/Grat, -1 Lee
    u = f.wind * np.clip(1 + p["wind_ref_height_gain"] * f.dz_wind, 0.6, 1.8)
    u = np.clip(u * (1 + p["wind_exposure_gain"] * exposure), 0, None)

    # Verfrachtung waehrend des Schneefalls: Lee bekommt mehr, Luv weniger
    windy = ramp(f.wind, 3.0, 10.0)
    dep = np.clip(1 + p["wind_drift_gain"] * f.sx * windy, 0.3, 2.0)
    snow_mm = snow_mm * dep

    # --- Neuschnee --------------------------------------------------------
    rho_new = p["new_density_min"] + 51.3 * np.exp(np.minimum(f.T, 1.0) / 2.6)
    rho_new = np.minimum(rho_new + 25.0 * np.clip(u - 4.0, 0, None), 320.0)
    new = 100.0 * snow_mm / rho_new                         # cm
    s.swe += snow_mm
    s.hs += new
    s.new_cm += new
    s.soft_cm += new
    s.since_cm += new
    snowing = new >= p["snowfall_event_cm_h"]
    s.age_h = np.where(snowing, 0.0, s.age_h + 1.0)
    # ruhiger Schneefall deckt alte Windspuren zu
    s.wind_work *= np.exp(-new / 5.0)

    # genug Neuschnee: Kruste/Firn begraben -> neue Oberflaeche
    buried = s.since_cm >= p["surface_reset_cm"]
    s.crust_cm[buried] = 0.0
    s.mf_cycles[buried] = 0.0
    s.rained[buried] = False

    # --- Windarbeit -------------------------------------------------------
    thr = p["wind_threshold_fresh"] + (p["wind_threshold_old"] - p["wind_threshold_fresh"]) \
        * np.clip(s.age_h / p["wind_threshold_age_h"], 0, 1)
    excess = np.clip(u - thr, 0, None) * (s.hs > 1)
    s.wind_work += excess
    erode = p["wind_erode_cm_per_ms_h"] * excess
    s.new_cm = np.clip(s.new_cm - erode, 0, None)
    s.soft_cm = np.clip(s.soft_cm - 0.5 * erode, 0, None)

    # --- Energie: Schmelzen oder Wiedergefrieren --------------------------
    albedo = p["albedo_old"] + (p["albedo_fresh"] - p["albedo_old"]) \
        * np.exp(-s.age_h / p["albedo_decay_h"])
    albedo = albedo - 0.05 * (s.lwc > 0.5)
    q = (p["melt_tf"] * f.T + p["melt_srf"] * (1 - albedo) * f.G
         - p["melt_offset"] * (1 - 0.6 * f.cloud))           # mm w.e./h
    has = s.hs > 0.5
    melt = np.where(has, np.minimum(np.clip(q, 0, None), s.swe), 0.0)
    refreeze = np.where(has, np.minimum(p["refreeze_gain"] * np.clip(-q, 0, None), s.lwc), 0.0)
    rain_on = np.where(has, rain_mm, 0.0)

    water_in = melt + rain_on
    s.lwc += water_in - refreeze
    pen = water_in * p["wet_cm_per_mm"]
    s.wet_depth = np.minimum(s.wet_depth + pen, p["wet_depth_max"])
    s.new_cm = np.clip(s.new_cm - pen, 0, None)              # nasser Neuschnee ist kein Pulver
    s.soft_cm = np.clip(s.soft_cm - pen, 0, None)
    s.since_cm = np.clip(s.since_cm - pen, 0, None)
    s.wet_phase |= s.lwc > p["wet_phase_mm"]
    s.rained |= rain_on > 0.2

    # Versickern, Abfluss
    over = np.clip(s.lwc - p["lwc_hold"], 0, None)
    runoff = p["lwc_drain"] * over
    s.lwc -= runoff
    s.swe = np.clip(s.swe - runoff, 0, None)               # Wasser verlaesst die Decke
    rho_bulk = np.clip(100 * s.swe / np.maximum(s.hs, 0.1), 80, 550)  # kg/m3
    s.hs = np.clip(s.hs - 100 * melt / rho_bulk, 0, None)    # geschmolzener Schnee sackt zusammen

    # ganz wieder gefroren -> Kruste, ein Zyklus mehr
    frozen = (s.wet_phase | (s.wet_depth > 0.3)) & (s.lwc < 0.05)
    s.crust_cm = np.where(frozen, np.maximum(s.crust_cm, s.wet_depth + 2.0 * s.rained), s.crust_cm)
    real = frozen & (s.wet_depth >= p["mf_min_depth_cm"])   # Sonnenharsch zaehlt nicht als Firn-Zyklus
    s.mf_cycles = np.where(real, s.mf_cycles + 1, s.mf_cycles)
    s.wet_depth = np.where(frozen, 0.0, s.wet_depth)
    s.since_cm = np.where(frozen, 0.0, s.since_cm)
    s.wet_phase &= ~frozen
    s.lwc = np.where(frozen, 0.0, s.lwc)

    # --- Setzung ----------------------------------------------------------
    warm = np.exp(0.08 * np.minimum(f.T, 0.0))
    s.new_cm *= (1 - p["settle_per_h"] * warm) * np.exp(-1.0 / p["new_snow_efold_h"])
    s.soft_cm *= (1 - 0.5 * p["settle_per_h"] * warm) * np.exp(-(0.5 + warm) / p["soft_efold_h"])
    target = 100 * s.swe / p["bulk_density_target"]          # cm bei Altschneedichte
    s.hs = np.where(s.hs > target, s.hs - (s.hs - target) / p["bulk_settle_h"] * (0.5 + warm), s.hs)

    # --- ausgeapert -------------------------------------------------------
    gone = (s.swe < 0.5) | (s.hs < 0.2)
    for name in ("hs", "swe", "new_cm", "soft_cm", "since_cm", "wind_work", "lwc",
                 "wet_depth", "crust_cm", "mf_cycles"):
        getattr(s, name)[gone] = 0.0
    s.wet_phase[gone] = False
    s.rained[gone] = False
    s.new_cm = np.minimum(s.new_cm, s.hs)
    s.soft_cm = np.minimum(s.soft_cm, s.hs)

    return {"melt": melt, "refreeze": refreeze, "snow_mm": snow_mm, "rain_mm": rain_on,
            "u": u, "q": q}
