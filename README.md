# DataGraph

DataGraph liest Datenpunkte aus Diagramm-Bildern aus, etwa aus Abbildungen in Papern, Datenblättern oder Screenshots. Bild laden, Achsen kalibrieren, Datenreihen festlegen: Die Werte werden automatisch erkannt oder per Klick gesetzt und lassen sich als CSV, als TXT oder über die Zwischenablage exportieren.

<p align="center">
  <img src="examples/Balkendiagramm.png" width="420" alt="Beispiel: Balkendiagramm mit Fehlerbalken">
</p>

## Unterstützte Diagrammtypen

| Typ | Auswertung |
|---|---|
| XY-Linie | Linie folgt der Farbe der Reihe, Abtastung wählbar (alle N Pixel, N Punkte, festes X-Raster) |
| XY-Punkte (Scatter) | Marker über Farbflecken oder über eine Form-Vorlage (Template) |
| Balkendiagramm vertikal / horizontal | Mittelwert sowie obere und untere Fehlergrenze je Kategorie und Reihe, auch schraffierte Balken |
| Kategorie-Punkte ± Fehler | wie Balken, aber mit Markern statt Balken |

## Funktionen

- **Bild laden** aus einer Datei (PNG, JPG, BMP) oder direkt aus der Zwischenablage (`Strg+V`)
- **Achsenkalibrierung** über zwei Referenzpunkte je Achse, linear oder logarithmisch, mit Lupe für pixelgenaues Setzen
- **Auswertebereich** aus Rechtecken und Polygonen, die sich vereinigen, abziehen und schneiden lassen, um z. B. Legende oder Beschriftungen auszublenden
- **Datenreihen** mit Pipette für die Farbe; Reihen können auch automatisch aus den Farben im Bild vorgeschlagen werden
- **Automatische Extraktion** je Reihe oder für alle Reihen auf einmal, mit Farbvorschau
- **Manuelle Eingabe**: Punkte setzen, verschieben und löschen; geführte Balkeneingabe (Mittelwert → obere → untere Fehlergrenze)
- **Werte fixieren**: Einmal ausgelesene Werte bleiben erhalten, wenn die Achsen später neu kalibriert werden
- **Projekte** speichern und laden (`.dgproj`) mit Undo/Redo
- **Export** als CSV oder TXT oder in die Zwischenablage; Trennzeichen, Dezimaltrennzeichen, Rundung und Tabellenlayout (breit, lang, „tidy“) sind einstellbar

## Installation

### Variante A: fertige EXE (Windows, ohne Python)

Die aktuelle `DataGraph.exe` gibt es unter [Releases](https://github.com/Tizian91/DataGraph/releases/latest). Herunterladen und starten, eine Installation ist nicht nötig.

### Variante B: aus dem Quellcode

Voraussetzung ist Python 3.11 oder neuer.

```bash
git clone https://github.com/Tizian91/DataGraph.git
cd DataGraph
pip install -r requirements.txt
python main.py
```

Ein Bild oder Projekt lässt sich auch direkt beim Start öffnen:

```bash
python main.py pfad/zum/diagramm.png
python main.py projekt.dgproj
```

## Bedienung in Kürze

Die Schritte entsprechen den Reitern in der Seitenleiste:

1. **Axes**: Je Achse zwei Referenzpunkte im Bild anklicken (`Set X1`, `Set X2`, …) und ihren Wert eintragen. Für logarithmische Achsen „Logarithmic“ anhaken.
2. **Region** (optional): Bereiche ausschließen, die nicht ausgewertet werden sollen.
3. **Series**: Reihen anlegen und ihre Farbe mit der Pipette aufnehmen, am besten aus der Legende. Bei Balkendiagrammen zusätzlich die Kategorien anlegen.
4. **Extract**: Automatisch extrahieren oder Werte manuell setzen bzw. korrigieren.
5. **Options**: Zahlenformat und Exportformat wählen, dann exportieren.

Oben in der Werkzeugleiste wird der Diagrammtyp gewählt.

| Taste | Funktion |
|---|---|
| `Strg+O` / `Strg+V` | Bild öffnen / einfügen |
| `Strg+S` / `Strg+Umschalt+O` | Projekt speichern / öffnen |
| `Strg+Z` / `Strg+Y` | Rückgängig / Wiederholen |
| `Strg+0`, `Strg++`, `Strg+-` | Zoom einpassen / vergrößern / verkleinern |
| `Strg+Umschalt+C` | Datentabelle in die Zwischenablage kopieren |
| `S` | Bei der geführten Balkeneingabe den angefragten Punkt überspringen |
| `Entf` | Markierten Punkt löschen |
| `Esc` | Aktuelles Werkzeug abbrechen |

## Eigene EXE bauen

```bat
build_exe.bat
```

Das Skript erzeugt zwei Varianten mit PyInstaller:

- `dist\DataGraph\DataGraph.exe`: Ordner-Version, startet schnell; den ganzen Ordner zusammen lassen
- `dist\DataGraph.exe`: einzelne Datei, startet etwas langsamer, lässt sich leicht weitergeben

## Tests

```bash
pytest tests
```

`tests/test_analysis.py` prüft die Erkennung an synthetischen Matplotlib-Diagrammen mit bekannten Werten. `tests/eval_examples.py` gibt die erkannten Werte für die Bilder in `examples/` aus und dient zur manuellen Kontrolle.

## Projektstruktur

```
main.py                 Einstiegspunkt
datagraph/
  core/                 Datenmodell, Achsenkalibrierung, Bereiche, Undo
  analysis/             Bildanalyse: Farben, Linien, Marker, Balken
  export/               Ergebnistabellen und CSV/TXT-Export
  ui/                   Hauptfenster, Bildansicht, Lupe (PySide6)
examples/               Beispieldiagramme
tests/                  Tests
```

## Lizenz

[MIT](LICENSE)
