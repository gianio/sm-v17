"""snowclass -- eigenstaendige Regelengine fuer Schneeklassen zum Skifahren.

Unabhaengig von model/ und variant_a/: kein SNOWPACK, keine Powder-Engine.
Ein Zustandsautomat pro Rasterzelle verfolgt nur die SchneeOBERFLAECHE
(Neuschnee, Wind, Schmelzen/Wiedergefrieren, Kruste, Schneehoehe) und
ordnet sie einer der 8 Klassen zu, die man in der App melden kann.

    terrain.py  Gelaende (DEM -> Neigung, Exposition, Horizont, Windexposition)
    weather.py  stuendliches Wetter (Open-Meteo oder synthetisch) -> pro Zelle
    solar.py    Sonnenstand, Strahlung auf dem geneigten Hang
    engine.py   Zustand der Oberflaeche, Stunde fuer Stunde
    rules.py    DIE REGELN: Zustand -> Klasse (+ Konfidenz, 2. Klasse)
    export.py   GeoTIFF, PNG-Overlay, manifest.json, preview.html
"""
