# Snelstart (5 min)

Van niets naar je eerste prognose — met **demodata**, dus je hebt nog geen eigen data nodig.

!!! tip "Eerst installeren"
    Nog niet geïnstalleerd? Zie [Installeren](installeren.md) (drie commando's).

## 1. Projectmap aanmaken en demodata ophalen

```bash
mkdir mijn-prognose && cd mijn-prognose
studentprognose init
```

`init` maakt de mapstructuur en een `configuration/configuration.json` met alle standaardwaarden. Aan het einde vraagt het of je demodata wilt downloaden (8 MB: telbestanden, oktobertelling en individuele aanmelddata):

```
Wil je demodata downloaden om direct te starten? (8 MB, ~10 sec) [j/n]: j
  Downloaden...
  demo-data.zip: 5.60MB [00:08, 700kB/s]
  Uitpakken...
  Demodata geïnstalleerd in data/input_raw/ ✓
```

Kies `n` als je meteen je eigen data wilt gebruiken — zie dan [Je data klaarzetten](je-data-voorbereiden.md).

## 2. Draaien

```bash
studentprognose -y 2024 -w 6
```

Zonder `-d` draait het **CWF-model**: per opleiding een prognose met een bandbreedte en een betrouwbaarheidslabel. `-y 2024 -w 6` betekent: voorspel collegejaar 2024 met de aanmeldingen tot en met week 6.

Wat er op het scherm verschijnt (ingekort):

```
Model: CWF (standaard, -d cwf). Kies -d c, -d i of -d b voor het cumulatieve, individuele of gecombineerde spoor.
Loading configuration...
==== Valideren van ruwe inputdata ====

  Bestand                                     Status    Nodig voor
  ──────────────────────────────────────────────────────────────────
  data/input_raw/telbestanden                 ✓         -d cwf (standaard), -d cumulative, -d both
  data/input_raw/individuele_aanmelddata.csv  ✓         -d individual, -d both
  data/input_raw/oktober_bestand.xlsx         ✓         -d cwf (standaard), -d cumulative, -d both

  Alle bestanden aanwezig — alle modi beschikbaar.

  [WAARSCHUWING] Telbestanden jaar 2024: gaten gevonden tussen weken: week 35 → week 40
  ...
==== Validatie voltooid ====

==== Processing raw input data ====
[1/4] Rowbinding telbestanden...        → data/input/vooraanmeldingen_cumulatief.csv
[2/4] Interpolating missing weeks...    → data/input/vooraanmeldingen_cumulatief.csv
[3/4] Calculating student counts...     → data/input/student_count_*.xlsx
[4/4] Copying direct files...           → data/input/vooraanmeldingen_individueel.csv
==== ETL complete ====
Loading data...
Preprocessing...

========================================
  Dataset:       cwf
  Trainingsdata: jaren 2020-2026
  Voorspelling:  jaar [2024], vanaf week [6]
  Voorspelt:     eindinstroom (met predictie-interval en betrouwbaarheidslabel)
========================================

Predicting first-years: 2024-6...
Start parallel predicting (CWF)...
Postprocessing...
Saving output...
```

!!! note "Waarschuwingen zijn normaal bij de demodata"
    - **Zomergaten** — week 35–40 ontbreken in de telbestanden (Studielink levert in die periode niet). Deze waarschuwing kun je negeren.
    - **Trend-realisme** — meldingen als *"CWF-prognose wijkt sterk af van vorig jaar"* vergelijken de prognose met de aanmeldingen van vorig jaar op dezelfde week. Op de synthetische demodata zijn dat er veel; op je eigen data zijn ze een signaal om een opleiding na te lopen. Met `--no-warnings` houd je de uitvoer rustig.

Een run duurt op de demodata typisch **een minuut**, afhankelijk van je machine.

!!! tip "Geen oktobertelling?"
    Het CWF-model leert van de werkelijke instroom van eerdere jaren (de oktobertelling). Ontbreekt `oktober_bestand.xlsx`, dan stopt de run meteen met een melding. Zonder oktobertelling kan alleen het individuele spoor een prognose maken: `studentprognose -y 2024 -w 6 -d i` (dat vraagt individuele aanmelddata).

## 3. Resultaat bekijken

De output staat in `data/output/`. Open **`output_first-years_cwf.xlsx`** en kijk naar de rijen van week 6:

| Kolom | Wat het is |
|-------|-----------|
| `Prognose_cwf` | Verwachte eerstejaarsinstroom per opleiding × herkomst |
| `cwf_ondergrens` / `cwf_bovengrens` | Het 95%-predictie-interval: hier valt de instroom naar verwachting tussen |
| `cwf_betrouwbaarheid` | **Groen** (solide), **Oranje** (bruikbare indicatie) of **Rood** (alleen een indicatie) |

In week 6 is het nog vroeg in de aanmeldcyclus. Verwacht dus vooral Oranje en Rood en brede intervallen: het model weet het nog niet zeker, en dat zegt het ook. Draai je later in het jaar (bijv. `-w 26`), dan worden de intervallen smaller en verschijnen er Groene prognoses.

Wil je het visueel? Voeg `--dashboard` toe:

```bash
studentprognose -y 2024 -w 26 --dashboard
```

Het dashboard staat in `data/output/visualisations/cwf/dashboard.html`:

![CWF-dashboard met de tegels per betrouwbaarheidslabel, hoe vaak de instroom binnen de marge viel en de tabel met prognose en marge per opleiding en herkomst](assets/cwf-dashboard.png)

*Voorbeelddashboard op de demodata: hoeveel prognoses Groen, Oranje en Rood zijn, hoe vaak de werkelijke instroom binnen de marge viel, en per opleiding en herkomst de prognose met marge. Zie [Output lezen](output-begrijpen.md#cwf-dashboard-cwfdashboardhtml) voor alle onderdelen.*

## Wat nu?

| Ik wil… | Ga naar |
|---------|---------|
| Mijn eigen data gebruiken | [Je data klaarzetten](je-data-voorbereiden.md) |
| Begrijpen wat `-w`, `-y` en `-d` doen | [Draaien & CLI](aan-de-slag.md) |
| Weten hoe het CWF-model tot interval en label komt | [CWF-model](methodologie/cwf.md) |
| Het cumulatieve of individuele spoor draaien (`-d c`, `-d i`, `-d b`) | [Draaien & CLI → Andere modellen](aan-de-slag.md#andere-modellen-d-c-d-i-d-b) |
| De output-cijfers interpreteren | [Output lezen](output-begrijpen.md) |
| Mijn eigen instelling instellen | [Configuratie](configuratie.md) |
| Weten hoe de modellen werken | [Methodologie](methodologie/index.md) |

!!! note "Kom je een term niet tegen?"
    De [Begrippenlijst](begrippen.md) legt peilweek, spoor, ETL, ensemble en de rest in gewone taal uit.
