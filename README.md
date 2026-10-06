# OOH Rating

Analyse und Bewertung von Außenwerbeflächen (Out-of-Home, OOH) in deutschen Städten.

Das Projekt lädt regelmäßig den Bestand an Plakatflächen (Großflächen `GF` und Ganzsäulen `GZ`) samt Preisen, Kontakten und Verfügbarkeit pro Dekade über die API von crossvertise herunter. Aus den Snapshots wird je Stadt eine Historie aufgebaut, aus der sich ablesen lässt, welche Fläche wann gebucht wurde. Auf dieser Basis werden Modelle trainiert, die

- die **Buchungswahrscheinlichkeit** einer Fläche/Dekade vorhersagen,
- einen **fairen Preis** schätzen und Flächen als günstig/teuer bzw. unter-/überbewertet einstufen,
- eine **Preisempfehlung** zur Maximierung des erwarteten Umsatzes geben,
- alle **Städte miteinander vergleichen** (Preisniveau, Nachfrage, Dichte der Flächen) und ein **gemeinsames Rating** für alle Flächen berechnen.

Ergänzend gibt es eine interaktive Karte, um die Flächen einer Stadt zu erkunden.

## Begriffe

| Begriff | Bedeutung |
|---|---|
| Dekade | Buchungszeitraum, durchnummeriert ab Jahresbeginn: ungerade Dekaden 11 Tage, gerade Dekaden 10 Tage (`get_data.datum` → Startdatum, `get_data.decade_days` → Länge). Eine Fläche wird immer für die ganze Dekade gebucht. |
| Preis | Preis **pro Tag** (Angabe der Quelle, für 10- und 11-Tage-Dekaden gleich). Preis einer Buchung = Preis · Dekadenlänge. |
| Snapshot | Stand aller Flächen eines Gebiets an einem Tag (`<stadt>_<YYYY-MM-DD>.parquet.gzip`) |
| Master | Aus allen Snapshots zusammengeführte Historie eines Gebiets (`<stadt>_master.parquet.gzip`) |
| Kontakte | Werbewirksame Kontakte der Fläche (Angabe der Quelle) |
| TKP | Tausend-Kontakt-Preis **pro Dekade** = Preis/Tag · Dekadenlänge / Kontakte · 1000 (`get_data.tkp_decade`). Preis/Tag / Kontakte · 1000 allein ist der TKP pro Tag. |

Status-Codes der Spalte `booked` im Master:

| Code | Bedeutung |
|---|---|
| 0 | frei – noch buchbar |
| 1 | gebucht – beim letzten Snapshot nicht verfügbar |
| 2 | unverkauft – Buchungsfenster geschlossen, Slot war frei |
| 3 | zurückgezogen – Fläche verschwand aus der API, Ausgang unbekannt (nicht fürs Training verwenden) |

## Ordnerstruktur

```
OOH_Rating/
├── get_data.py                          Datenbeschaffung, Master-Pflege, Feature-Aufbereitung
├── model_main.py                        Random-Forest-Analyse pro Gebiet (Buchungsklassifikation)
├── train_hamburg_booking_probability.py Kalibriertes Buchungswahrscheinlichkeits-Modell für Hamburg
├── price_model.py                       Preisbewertung und Preisempfehlung (ein Gebiet)
├── compare_areas.py                     Städtevergleich und gemeinsames Rating (alle Gebiete)
├── map_app.py                           Interaktive Karte der Flächen (Flask + Leaflet)
├── PlottingForPaper.ipynb               Abbildungen für das Paper
├── plot_layout.mplstyle                 Matplotlib-Stylesheet für alle Plots
├── test.bat                             Beispielaufruf von update_master
├── hamburg_analysis.pdf                 Ergebnisbericht Hamburg
│
├── datasets/
│   ├── areas.json                       Bounding-Boxes der Gebiete (neLat, neLng, swLat, swLng)
│   ├── <stadt>_<datum>.parquet.gzip     Snapshots
│   ├── <stadt>_master.parquet.gzip      Master-Dateien
│   ├── <stadt>_master_old.parquet.gzip  Sicherung des alten Masters (von rebuild_master angelegt)
│   ├── prepared_data/                   Aufbereitete Feature-Datensätze und Panel-Dateien
│   ├── legacy/                          Alte Snapshots im JSON-Format
│   └── raw_<stadt>/                     Rohdaten (dataDDMMYY.json)
│
└── models/
    ├── model_<stadt>.pkl                Trainierte Random-Forest-Modelle (model_main)
    ├── hamburg_booking_probability_model.joblib
    ├── <stadt>_price_rating.csv         Ergebnis der Preisbewertung (price_model)
    ├── area_comparison.csv              Kennzahlen je Stadt (compare_areas)
    ├── all_areas_rating.csv             Gemeinsames Rating aller Flächen (compare_areas)
    ├── price_response_by_area.csv       Preisreaktion gepoolt / je Stadt / ohne Stadt (compare_areas)
    └── plots/                           PR-Kurven, Balkendiagramme, Preismodell-PDFs (nicht versioniert)
```

## Workflow und wichtigste Funktionen

### 1. Daten beschaffen – `get_data.py`

```python
from get_data import add_region, load_area

add_region(neLat, neLng, swLat, swLng, "neustadt")  # neues Gebiet in areas.json eintragen
load_area("hamburg")                                # Snapshot herunterladen -> datasets/hamburg_<heute>.parquet.gzip
```

`load_area` fragt die Flächen innerhalb der Bounding-Box ab, lädt nach Rückfrage die Verfügbarkeit jeder Fläche und speichert den Snapshot als Parquet.

### 2. Master-Historie pflegen – `get_data.py`

```python
from get_data import update_master, rebuild_master, build_panel

update_master("hamburg_2026-10-01")  # einen neuen Snapshot in den Master einarbeiten
rebuild_master("hamburg")            # Master komplett aus allen Snapshots neu aufbauen (alter Master -> *_master_old)
build_panel("hamburg")               # Panel (Snapshot × Fläche × Dekade) für price_model erzeugen
```

Der Master enthält neben den Snapshot-Spalten u. a. `first_seen`, `price_first`, `price_at_booking`, `closed_at`, `left_censored`, `n_releases` und `id_active`. Snapshots werden über `list_snapshots` aus Parquet-, Legacy- und Rohdaten gesammelt (Groß-/Kleinschreibung im Dateinamen egal, z. B. `Oldenburg_2026-10-01`).

`update_master` lehnt Snapshots ab, die älter als der Master sind oder weniger als 90 % der aktiven Flächen enthalten (vermutlich unvollständiger Download); mit `force=True` lässt sich das übergehen. Hat ein Master noch das alte Format, muss einmalig `rebuild_master` laufen.

Alle Gebiete auf einmal neu aufbauen:

```bash
python compare_areas.py --build
```

### 3. Features aufbereiten – `get_data.prepare_data`

```python
prepare_data("hamburg_master")  # -> datasets/prepared_data/hamburg_master.parquet.gzip
```

Berechnet pro Fläche Nachbarschafts-Features (mittlere Kontakte, TKP und Anzahl anderer Flächen im Umkreis von 0–500 m), den eigenen TKP und die Vorlaufzeit bis zum Termin.

### 4. Modelle

- **`model_main.area_analysis(area, model_type="classifier")`** – trainiert einen Random Forest auf den aufbereiteten Daten eines Gebiets, gibt Kennzahlen (ROC-AUC, PR-AUC, Konfusionsmatrix) aus und speichert Modell und Plots. `feature_analysis(area)` untersucht den Einfluss einzelner Feature-Gruppen.
- **`python train_hamburg_booking_probability.py`** – kalibriertes Random-Forest-Modell für P(gebucht) in Hamburg, nur mit Informationen, die zum Snapshot-Zeitpunkt bekannt sind; Validierung gruppiert nach Fläche.
- **`python price_model.py <stadt> [beta]`** – mehrstufige Preisbewertung (benötigt Master und Panel):
  1. Flächen-Features inkl. Nachbarschaft,
  2. hedonisches Modell für den fairen Preis → Preisverhältnis,
  3. Abverkaufsmodell P(verkauft | Features, Preisverhältnis),
  4. Preisreaktion per Double/Debiased ML,
  5. Buchungs-Hazard für noch offene Slots,
  6. Preisempfehlung durch Maximierung des erwarteten Umsatzes.

  Ergebnis: `models/<stadt>_price_rating.csv` und `models/plots/<stadt>_price_model.pdf`. Eine Preisempfehlung wird nur ausgegeben, wenn die geschätzte Preisreaktion signifikant negativ ist; mit `beta` lässt sich eine angenommene Preisreaktion für Szenarien vorgeben.

  In das Abverkaufsmodell gehen nur Slots mit endgültigem Ausgang ein (Dekaden, deren Buchungsfenster geschlossen ist). Gebuchte Slots noch offener Dekaden werden bewusst ausgeschlossen, sonst sähe das Modell für diese Dekaden nur Verkäufe.

#### Dekadenlänge (10 / 11 Tage)

Der Preis pro Tag ist für 10- und 11-Tage-Dekaden derselbe (bei 99,6 % der Flächen), eine 11-Tage-Dekade kostet also 10 % mehr. Berücksichtigt wird das so:

- `decade_days` ist Merkmal im Abverkaufs-, Hazard- und Buchungsmodell (`price_model.py`, `compare_areas.py`, `train_hamburg_booking_probability.py`) sowie in `prepare_data`.
- Erwarteter Umsatz in der Preisempfehlung = Preis/Tag · Dekadenlänge · P(verkauft), also in € je Buchung, gemittelt über die Dekaden.
- TKP-Werte sind TKP pro Dekade (`tkp_decade_10d` / `tkp_decade_11d` in den CSV-Dateien, `median_tkp_decade` im Städtevergleich, in `prepare_data` mit der Länge der jeweiligen Dekade).

Befund (Oktober 2026, alle Städte): Obwohl sie insgesamt teurer sind, werden 11-Tage-Dekaden bei gleicher Vorlaufzeit häufiger gebucht (Logit-Effekt ≈ +0,37 im Hazard-Modell, kontrolliert für Saisontrend, Vorlauf, Stadt und Snapshot). Mit bisher nur wenigen abgeschlossenen Dekaden lässt sich das nicht vollständig von Kalendereffekten trennen. Auf die Modelle wirkt sich das Merkmal kaum aus: Die ROC-AUC des gemeinsamen Abverkaufsmodells steigt von 0,761 auf 0,764, die Preisreaktion bleibt praktisch gleich (β = −0,34 → −0,35), und auch die Preisempfehlungen ändern sich nicht nennenswert. Das liegt daran, dass die Modelle die Dekadennummer schon vorher kannten und der Tagespreis sowie das Preisverhältnis nicht von der Dekadenlänge abhängen. Die korrekte Einheit ist vor allem für die ausgewiesenen Beträge wichtig (TKP, Umsatz je Buchung).

### 5. Städtevergleich und gemeinsames Rating – `compare_areas.py`

```bash
python compare_areas.py --build   # Master + Panel aller Gebiete neu bauen, dann vergleichen
python compare_areas.py           # nur vergleichen (Master und Panel müssen existieren)
```

Die Gebiete, Einwohnerzahlen (gerundet, ca. 2023, nur als grobes Größenmaß) und Stadtzentren stehen im Dictionary `AREAS` am Anfang der Datei. Ein neues Gebiet muss dort eingetragen werden.

Schritte:

1. **Kennzahlen je Stadt**: Anzahl Flächen, Flächen pro 10.000 Einwohner (nur Kernstadt), Median von Preis, Kontakten und TKP, Dichte (Flächen im Umkreis von 500 m), Abverkauf in den Dekaden, die in allen Städten abgeschlossen sind.
2. **Nationaler fairer Preis**: Modell ohne Stadtidentität, Koordinaten und Nachbarpreise, vorhergesagt per *leave-one-area-out* („Was würde diese Fläche in den anderen Städten kosten?“). Die mittlere Abweichung je Stadt ist der **regionale Preisaufschlag**.
3. **Fairer Preis innerhalb der Stadt**: gleiches Modell mit Stadt als Merkmal → Preisverhältnis für die Bewertung innerhalb der Stadt.
4. **Gemeinsames Abverkaufsmodell** über alle Städte, zusätzlich per *leave-one-area-out* geprüft (Übertragbarkeit auf eine neue Stadt).
5. **Preisreaktion (Double ML)** gepoolt, je Stadt und jeweils ohne eine Stadt (Robustheit).
6. **Gemeinsames Rating** je Fläche:
   - Score 0–100 = 60 % Preis-Leistung (nationaler fairer Preis / Preis) + 40 % Nachfrage (Buchungswahrscheinlichkeit relativ zur eigenen Stadt), jeweils als Perzentil über alle Flächen,
   - Klassen A (beste 20 %) bis E (schlechteste 20 %),
   - zusätzlich `rating_within_area` (günstig / fair / teuer innerhalb der Stadt).
7. **Preisempfehlung** (nur wenn die gepoolte Preisreaktion signifikant negativ ist, konservativ):
   - Flächen unter ihrem fairen Preis in der Stadt (Preis < 95 % des fairen Preises) → Anhebung Richtung fairer Preis, höchstens +20 %, und nur, wenn der erwartete Umsatz je Slot steigt,
   - alle anderen Flächen → Preis beibehalten; teure, selten gebuchte Flächen werden markiert („Senkung lohnt laut Modell nicht“, weil die Nachfrage kaum auf den Preis reagiert),
   - Spalten in `all_areas_rating.csv`: `recommended_price`, `recommended_change_pct`, `p_sold_recommended`, `revenue_change_pct`, `recommendation`.

Ergebnis: `models/area_comparison.csv`, `models/all_areas_rating.csv`, `models/price_response_by_area.csv` und `models/plots/area_comparison.pdf` (Kennzahlen, regionaler Preisaufschlag, Effekte der Dichte und der Entfernung zum Zentrum, Rating je Stadt).

Die CSV-Dateien nutzen `;` als Trennzeichen und `,` als Dezimalzeichen (öffnen direkt in einem deutschen Excel).

#### Stand der Ergebnisse (Oktober 2026, 12 Städte, 10.782 Flächen)

- Die Preise folgen bundesweit fast derselben Formel aus Kontakten, Format und Beleuchtung; ein Modell ohne die jeweilige Stadt erklärt 80 % ihrer Preise. Der regionale Preisaufschlag liegt zwischen −9 % (Wetzlar, Bayreuth) und +14 % (Nördlingen; Hamburg +12 %) und hängt nicht mit der Nachfrage zusammen.
- Allein stehende Flächen (keine andere im Umkreis von 500 m) sind pro Kontakt etwa 26 % teurer und werden trotzdem etwa 8 Prozentpunkte häufiger gebucht; in Clustern mit mehr als 40 Flächen ist es umgekehrt.
- Preisreaktion gepoolt: +10 % Preis → etwa −2,6 % Buchungen; ohne jede einzelne Stadt weiterhin signifikant, in Hamburg und Leipzig allein aber kein Effekt messbar. Die Schätzung beruht auf beobachteten, nicht experimentellen Daten.
- Preisempfehlung: 3.883 Flächen (36 %) liegen unter ihrem fairen Preis und würden angehoben (Median +13,7 %, erwarteter Umsatz je Slot Median +10 %).
- Die Gewichtung des Ratings (60/40) ist gesetzt, nicht geschätzt. Vorhersagen für eine Stadt ohne eigene Daten sind deutlich schwächer (AUC 0,66 statt 0,76).

### 6. Karte – `map_app.py`

```bash
python map_app.py
```

Danach http://127.0.0.1:5000 öffnen. Stadt und Datei (Master oder Snapshot) wählen, Flächen nach Typ, Beleuchtung und Name/PLZ filtern. Ein Klick auf eine Fläche zeigt Details und den Buchungsstatus je Dekade.

Liegen die Ergebnisse von `compare_areas.py` in `models/` (`all_areas_rating.csv`, `area_comparison.csv`, `price_response_by_area.csv`), zeigt die Karte zusätzlich die Analyse:

- **Farbe** wählbar: Anteil gebuchter Dekaden, Rating-Klasse A–E, Preis vs. fairer Preis in der Stadt, Buchungswahrscheinlichkeit oder Preisempfehlung,
- **Filter** nach Rating-Klasse und „nur Flächen mit Preisempfehlung“,
- **Popup** mit Abschnitt „Bewertung“ (Klasse und Score, fairer Preis in der Stadt und bundesweit, Buchungswahrscheinlichkeit, Dichte, Entfernung zum Zentrum) und der Preisempfehlung (neuer Preis, erwartete Änderung von Buchungswahrscheinlichkeit und Umsatz),
- **Seitenleiste** mit den Kennzahlen der Stadt (Abverkauf, regionaler Preisaufschlag, Preisreaktion der Stadt und aller Städte, Verteilung der Klassen) und den bestbewerteten Flächen der aktuellen Auswahl (Klick springt zur Fläche).

Nach einem neuen Lauf von `compare_areas.py` lädt die Karte die Ergebnisse automatisch neu (Seite neu laden genügt).

## Offene Punkte

- `model_main.py` und `train_hamburg_booking_probability.py` kennen die neuen Status-Codes 2 und 3 noch nicht.

## Installation

Python 3.12. Benötigte Pakete:

```bash
pip install pandas numpy pyarrow geopandas scikit-learn matplotlib joblib requests tqdm flask
```

Alle Skripte erwarten, dass sie aus dem Projektordner gestartet werden (relative Pfade auf `datasets/` und `models/`).
