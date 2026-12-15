# snowclass – Schneeklassen-Engine (MVP Grüsch, 50 m)

Eigenständige Regelengine, **unabhängig** von `model/` (Powder-Engine) und
`variant_a/` (SNOWPACK). Sie gibt pro 50-m-Zelle eine der **8 Klassen aus dem
Meldeformular** aus (`web/src/components/reports/ReportSheet.jsx`), für
**Morgen (08), Mittag (12), Abend (16)**, für vergangene Tage und die Prognose.

| ID | Schlüssel | Klasse |
|---|---|---|
| 0 | `fresh_powder` | ❄️ Frischer Powder |
| 1 | `compact` | 🎿 Kompakt/Race |
| 2 | `firn` | 🌅 Firn |
| 3 | `breakable_crust` | 💥 Bruchharsch |
| 4 | `wind_pressed` | 💨 Windgepresst |
| 5 | `wet_snow` | 💧 Nassschnee |
| 6 | `hard_ice` | 🧊 Hart/Eis |
| 7 | `snow_free` | 🟫 Schneefrei |
| 255 | – | keine Aussage (> 50° steil) |

## Starten

```bash
pip install -r requirements.txt
python run_snowclass.py                     # Grüsch: 7 Tage zurück, 5 Tage Prognose
python run_snowclass.py --past 14
python run_snowclass.py --weather smn       # nur gemessene Vergangenheit
python run_snowclass.py --offline           # synthetisches Wetter, ohne Netz
python tools/test_snowclass.py              # Szenario-Tests aller Klassen
```

Laufzeit Grüsch (240 × 240 Zellen, 1. Oktober bis heute, stündlich): ~30 s.
Ausgabe in `outputs/snowclass/gruesch/` (git-ignoriert):

- `preview.html`: eigenständige Karte auf der swisstopo-Winterkarte mit Tagen,
  Tageszeit, Legende mit Anteilen, Klick-Popup und Kontrollpunkt-Tabelle
- `manifest.json`: Bounds (LV95 + WGS84), Zeitpunkte (`past`/`forecast`),
  Legende, Anteile pro Klasse. Das ist das Einzige, was die App lesen muss.
- `layers/class_<datum>_<HH>.png`: RGBA-Overlay WGS84 (Leaflet `imageOverlay`)
- `layers/data_<…>.png`: R = Klasse, G = zweitbeste Klasse, B = Konfidenz × 255
- `layers/class_<…>.tif`: GeoTIFF LV95, uint8 mit Farbtabelle (QGIS)

## Aufbau

```
terrain.py    swissALTIRegio (10 m COG) -> 50 m: Neigung, Exposition,
              Horizont (24 Richtungen, 6 km), Himmelssicht, Winstral-Sx (8 Windrichtungen)
stations.py   GEMESSENES Wetter: SwissMetNet (MeteoSwiss OGD), stündlich bis jetzt
              Temperatur/Feuchte als Höhenprofil (Inversionen!), Niederschlag Schiers
              + Höhenzuschlag, Wind Arosa/Weissfluhjoch, Strahlung -> Direkt/Diffus
weather.py    Prognose: Open-Meteo (IDW + Temperaturgradient); Composite = Messung,
              danach Prognose; synthetisches Wetter für --offline
solar.py      Sonnenstand, Strahlung auf dem Hang mit Schatten
engine.py     Zustand der OBERFLÄCHE pro Zelle, Stunde für Stunde
rules.py      Zustand -> Klasse (+ Konfidenz, zweitbeste Klasse)
export.py     GeoTIFF, PNG, manifest.json, preview.html
params.yaml   alle Schwellen und Faktoren (die Kalibrierung ändert nur diese Datei)
regions.yaml  Ausschnitte (Grüsch: LV95 2763–2775 / 1197–1209 km, 50 m, Stationen)
```

### Zustand pro Zelle (`engine.py`)

Kein Schneedeckenmodell, nur das, was die Oberfläche bestimmt: Schneehöhe und
Wasserwert, lockerer Neuschnee (setzt sich, altert, wird vom Wind gepresst oder
von Schmelze verbraucht), weicher Schnee darunter, Stunden seit dem Schneefall,
Windarbeit seit dem Neuschnee, Wasser in der Oberfläche, Kruste,
Schmelz-Gefrier-Zyklen.

Energie mit erweitertem Temperatur-Index (Pellicciotti 2005): Lufttemperatur
plus Strahlung auf dem Hang mal (1 − Albedo), Albedo altert mit der Oberfläche.
Ist die Bilanz negativ, gefriert das Wasser. Ganz gefroren wird es zur Kruste.
Ein Firn-Zyklus zählt erst, wenn die Oberfläche ≥ 1.5 cm tief nass war
(Sonnenharsch im Dezember ist kein Firn). ≥ 8 cm Neuschnee begraben Kruste und
Zyklen, und es entsteht eine neue Oberfläche.

### Regeln (`rules.py`)

```
kein Schnee ............................................ Schneefrei
Oberfläche NASS
    >= 2 Schmelz-Gefrier-Zyklen auf tragender Basis ..... Firn
    sonst (erstes Antauen, oder durchnässt) ............. Nassschnee
Oberfläche GEFROREN mit Kruste
    dünne Kruste über weichem Schnee .................... Bruchharsch
    dicke Kruste oder nichts Weiches darunter ........... Hart/Eis
Oberfläche TROCKEN, ohne Kruste
    Wind hat seit dem Neuschnee gearbeitet .............. Windgepresst
    >= ~10 cm Neuschnee, jünger als ~3 Tage ............. Frischer Powder
    sonst (gesetzter Altschnee) ......................... Kompakt/Race
```

Jede Bedingung ist eine weiche Rampe (`[a, b]` in `params.yaml → rules`).
Daraus folgt ein Score pro Klasse, die Konfidenz ist der Abstand zur zweiten.
Die **Tageszeit** braucht keine eigene Regel: Derselbe Südhang ist am Morgen
Hart/Eis, am Mittag Firn und am Abend Nassschnee, weil der Zustand stündlich
weiterläuft.

## Grenzen des MVP (ehrlich)

- **Nicht validiert.** Die Szenario-Tests prüfen die Logik, nicht die
  Wirklichkeit. Schwellen sind Startwerte aus der Literatur bzw. geschätzt.
- **Prognose:** Open-Meteo (frei, Ratenlimit). Ist es nicht erreichbar, endet
  die Karte bei der letzten Messung. Robuster wäre ICON-CH1/CH2 direkt aus
  MeteoSwiss OGD (`tools/ogd_extract.py` von Variant A als Vorlage).
- **Niederschlag** kommt von einer Talstation (Schiers) mit pauschalem
  Höhenzuschlag. Besser wäre CombiPrecip (Radar, 1 km).
- **Wald** ist nicht maskiert (Swisstopo TLM / WorldCover nachrüsten), Pisten
  sind nicht separat (präpariert ≠ Naturschnee).
- **Wind** ist Stationswind mal Geländeexposition, ohne echte Verfrachtung.

## Nächste Schritte

1. **Validierung mit Meldungen**: `reports` (Supabase) mit Schneetyp, Ort und
   Zeit gegen die Karte zur selben Stunde -> Wahrheitsmatrix pro Klasse,
   danach die Schwellen in `params.yaml` tunen.
2. **Schneehöhe gegen IMIS/SMN** (z. B. Davos, Weissfluhjoch) als Test des
   Niederschlags- und Schmelzteils.
3. **Prognose aus MeteoSwiss OGD** (ICON-CH1), CombiPrecip für den Niederschlag.
4. **Workflow** (GitHub Actions, 2–4× täglich), Kacheln über `tiles/worker`,
   Overlay in der App über `manifest.json`.
5. Größerer Ausschnitt bzw. die ganze Schweiz: Das Raster ist vektorisiert,
   der Aufwand wächst linear mit der Zellenzahl (CH bei 50 m ≈ 16 Mio. Zellen ->
   Kacheln rechnen).
