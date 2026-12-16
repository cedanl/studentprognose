<div align="center">
  <a href="https://github.com/cedanl/studentprognose">
    <img src="doc/header.svg" alt="Studentprognose" style="max-width: 100%;">
  </a>

  <h3>Voorspel je studentinstroom maanden vooruit — met je eigen data, op je eigen machine.</h3>

  <p>
    <a href="https://www.voxweb.nl/nieuws/de-universiteit-heeft-nu-haar-eigen-glazen-bol-nieuw-model-voorspelt-toekomstige-instroom-van-studenten"><img src="https://img.shields.io/badge/Ingezet_door-Radboud_Universiteit-darkred" alt="Radboud Universiteit"></a>
    <a href="https://github.com/cedanl"><img src="https://img.shields.io/badge/Onderhouden_door-CEDA-blue" alt="CEDA"></a>
    <img src="https://badgen.net/github/contributors/cedanl/studentprognose" alt="Contributors">
    <img src="https://img.shields.io/github/license/cedanl/studentprognose" alt="GitHub License">
    <a href="https://pypi.org/project/studentprognose/"><img src="https://img.shields.io/pypi/v/studentprognose" alt="PyPI"></a>
    <br>
    <a href="#"><img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python"></a>
    <img src="https://badgen.net/github/last-commit/cedanl/studentprognose" alt="GitHub Last Commit">
    <a href="#"><img src="https://custom-icon-badges.demolab.com/badge/Windows-0078D6?logo=windows11&logoColor=white" alt="Windows"></a>
    <a href="#"><img src="https://img.shields.io/badge/macOS-000000?logo=apple&logoColor=F0F0F0" alt="macOS"></a>
    <a href="#"><img src="https://img.shields.io/badge/Linux-FCC624?logo=linux&logoColor=black" alt="Linux"></a>
  </p>

</div>

> [!NOTE]
> Dit model is oorspronkelijk ontwikkeld door **Radboud Universiteit** en vervolgens samen met CEDA open source gemaakt zodat andere instellingen er ook van kunnen profiteren. Lees meer in het [VOX-artikel](https://www.voxweb.nl/nieuws/de-universiteit-heeft-nu-haar-eigen-glazen-bol-nieuw-model-voorspelt-toekomstige-instroom-van-studenten).

> [!TIP]
> **Zie het in actie:** bekijk een [voorbeeld-dashboard en een uitgewerkte prognose](https://cedanl.github.io/studentprognose/) op de documentatiesite — van vooraanmelders op een peilmoment naar het verwachte aantal inschrijvingen, met demodata.

<div align="center">

<br>

<img src="doc/studentprognose-walkthrough.gif" alt="Walkthrough van de grafische interface: project opzetten, configureren en een prognose draaien" width="760">

<sub>▶︎ De optionele <a href="https://cedanl.github.io/studentprognose/gui/">grafische interface</a> — zet een project op, stel je configuratie in en draai je eerste prognose, zonder één regel terminal.</sub>

</div>

Zo start je de interface hierboven (vanuit een clone van deze repository):

```bash
uv run --extra gui python -m gui
```

Open daarna [http://localhost:8080](http://localhost:8080) in je browser. Zie [Grafische interface](https://cedanl.github.io/studentprognose/gui/) voor de volledige uitleg — of gebruik de CLI hieronder.

---

## 📦 Aan de slag

Vereisten: **Python 3.12**

Installeer met [uv](https://docs.astral.sh/uv/):

```bash
uv tool install studentprognose
```

> Heb je uv nog niet? Eenmalig installeren met `curl -LsSf https://astral.sh/uv/install.sh | sh` (macOS/Linux) of `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"` (Windows). Voor pip-instructies, zie de [documentatie](https://cedanl.github.io/studentprognose/installeren/).

Na installatie:

```bash
studentprognose init           # mapstructuur aanmaken + demodata downloaden (optioneel)
studentprognose -y 2024 -w 6   # eerste prognose op demodata (CWF-model, de standaard)
```

Je krijgt per opleiding een verwachte instroom, een bandbreedte (95%-predictie-interval) en een betrouwbaarheidslabel (Groen/Oranje/Rood). `init` vraagt of je demodata wilt downloaden (6 MB) zodat je direct kunt starten. Kies `n` als je meteen je eigen data wilt gebruiken.

Voor geautomatiseerde runs (cron, taakplanner) — sla de interactieve prompt over:

```bash
studentprognose -w 6 -y 2024 --yes
```

> [!NOTE]
> Heb je afwijkende kolomnamen in je Studielink-export? Voeg een `"columns"`-blok toe aan `configuration/configuration.json`. Zie [Configuratie](https://cedanl.github.io/studentprognose/configuratie/) voor uitleg en voorbeelden.

Zie de [documentatie](https://cedanl.github.io/studentprognose/aan-de-slag/) voor een complete walkthrough met uitleg over Python-installatie, data klaarzetten en veelvoorkomende fouten.

### 🏛️ Draaien op het dataplatform van je instelling

Wil je Studentprognose draaien op het dataplatform van je instelling, zoals Microsoft Fabric of Databricks? Daarvoor is er een aparte, **privé** repository voor onderwijsinstellingen: [cedanl/studentprognose-platforms](https://github.com/cedanl/studentprognose-platforms). Daarin staan kant-en-klare notebooks, SQL en uitleg per platform, die instellingen met elkaar delen.

Toegang vraag je aan via **[ceda@surf.nl](mailto:ceda@surf.nl)**. Zonder toegang geeft de link een 404-pagina.

---

## Waarom dit model?

Dit model is gebouwd voor **data-analisten bij Nederlandse onderwijsinstellingen** die werken met Studielink-data. Je hebt geen machine learning-expertise nodig.

| | |
|---|---|
| **Bring Your Own Data** | Je levert je eigen data aan — er wordt niets extern gedeeld |
| **Privacy-vriendelijk** | Draait volledig lokaal op je eigen machine. Technische foutmeldingen (zonder data) delen met CEDA kan, maar alleen als je daar zelf voor kiest ([meer](https://cedanl.github.io/studentprognose/foutmeldingen/)) |
| **Open source** | Transparant, aanpasbaar en gratis te gebruiken |
| **Demodata via init** | Direct uitproberen zonder eigen data — `studentprognose init` downloadt 6 MB demodata (telbestanden, oktobertelling en individuele aanmelddata) op aanvraag |

---

## 📊 Presentatie

Een introductie tot Studentprognose (HOlink 2026): waarom instroomprognose lastig is, hoe het model werkt en hoe je ermee aan de slag gaat.

- 📥 [Download de presentatie (PowerPoint)](doc/presentation/HOlink_studentprognose.pptx)
- 🌐 [Bekijk online in de documentatie](https://cedanl.github.io/studentprognose/presentatie/)

---

## 🛠️ Aan de slag voor ontwikkelaars

**Via de broncode** (met demodata):

```bash
# 1. Installeer uv (zie https://docs.astral.sh/uv/getting-started/installation/)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Clone de repository
git clone https://github.com/cedanl/studentprognose.git
cd studentprognose

# 3. Draai het model met demodata (CWF-model, de standaard)
uv run studentprognose -w 6 -y 2024
```

> [!NOTE]
> Demodata is meegeleverd in `data/input_raw/`, zodat je direct kunt starten. Gebruik `-y 2021` t/m `-y 2024` en `-w 1` t/m `-w 52`: het CWF-model leert van eerdere jaren, dus het eerste demojaar (2020) heeft geen voorgangers. In 2024 zie je ook Oranje labels, en later in het jaar (bijv. `-w 26`) Groene.

---

## 🖥️ Grafische interface (optioneel)

Liever klikken dan typen? Er is een optionele webinterface (NiceGUI) die de CLI omhult — een project opzetten, de configuratie instellen en voorspellingen draaien, zonder terminalkennis. Je draait haar vanuit een clone van deze repository:

```bash
uv run --extra gui python -m gui
```

Open daarna [http://localhost:8080](http://localhost:8080) in je browser. De interface is een schil rond dezelfde CLI; alles wat je in de GUI doet kun je ook op de opdrachtregel doen. Zie [Grafische interface](https://cedanl.github.io/studentprognose/gui/) in de documentatie.

---

## ✨ Gebruik

> [!IMPORTANT]
> Dit model werkt met **Studielink-telbestanden** en de **oktobertelling** van je instelling (de werkelijke eerstejaarsinstroom van eerdere jaren). Je hebt deze data nodig om voorspellingen te maken voor jouw instelling; de meegeleverde demodata laat je het model eerst uitproberen. Zie [Je data voorbereiden](https://cedanl.github.io/studentprognose/je-data-voorbereiden/).


```bash
studentprognose -w 6 -y 2024                  # CWF-prognose + interval + label voor week 6
studentprognose -w 10 : 20 -y 2023            # weekbereik
studentprognose -w 16 -y 2025 --dashboard     # met interactief dashboard
studentprognose --institution 21PC             # scoop de teldata op je eigen instelling

studentprognose benchmark -d cwf -w 12         # backtest van het CWF-model
```

Andere modellen kies je met `-d`; bestaande scripts met `-d c` of `-d b` blijven gewoon werken:

```bash
studentprognose -d c -w 6 -y 2024              # cumulatief spoor (SARIMA + XGBoost + ratio)
studentprognose -d i -w 6 -y 2024              # individueel spoor (geen oktobertelling nodig)
studentprognose -y 2023 2024 -w 10 : 20 -d b  # meerdere jaren, beide sporen (ensemble)
studentprognose benchmark -d c -w 12           # vergelijk alternatieve modellen voor het cumulatieve spoor
studentprognose tune -d c -w 12                # stem hyperparameters af (cumulatieve regressor)
```

> [!NOTE]
> Tot en met v1.8 draaide `studentprognose` zonder `-d` beide sporen (`-d b`). Nu is dat het CWF-model. Draai je de tool vanuit een taakplanner zonder `-d` en wil je het oude gedrag houden, voeg dan `-d b` toe.

| Vlag | Beschrijving | Opties |
|------|-------------|--------|
| `-w` | Voorspelweek(en) | weeknummers of bereik, bijv. `10 : 20` |
| `-y` | Voorspeljaar(en) | bijv. `2024` of `2023 2024` |
| `-d` | Model | `cwf` (standaard), `c`umulative, `i`ndividual, `b`oth |
| `--institution` | Beperk teldata tot instelling(en) | Brincode(s), bijv. `21PC`; standaard alle |
| `--noetl` | Sla ETL over | als je al verwerkte data in `data/input/` hebt |
| `--yes` | Sla interactieve prompts over | voor CI/CD en cron |
| `--no-warnings` | Onderdruk UserWarning-meldingen | als bekende warnings de uitvoer onoverzichtelijk maken |

### Modellen

| Model | `-d` | Data | Wat je krijgt |
|-------|------|------|---------------|
| **CWF** (standaard) | `cwf` | Telbestanden + oktobertelling | Eindinstroom uit de aanmeldingen met een recency-gewogen ratio, inclusief **95%-predictie-interval** en **betrouwbaarheidslabel** (Groen/Oranje/Rood) |

Het [CWF-model](https://cedanl.github.io/studentprognose/methodologie/cwf/) (confidence-weighted forecast) is de hoofdroute omdat het niet alleen een getal geeft, maar ook hoe zeker dat getal is: de bandbreedte en het label vertellen per opleiding of je de prognose kunt gebruiken of kritisch moet bekijken. Het model is gebaseerd op het model van Radboud Institutional Research (MIT-licentie).

**Andere modellen.** Het oorspronkelijke ensemble blijft beschikbaar, bijvoorbeeld om je prognoses te vergelijken met eerdere runs. Heb je (nog) geen oktobertelling, dan is het individuele spoor de enige route: dat leert van de inschrijfstatus per aanmelder in plaats van van de instroom van eerdere jaren.

| Model | `-d` | Data | Wat je krijgt |
|-------|------|------|---------------|
| **Cumulatief** | `c` | Studielink-telbestanden | SARIMA-extrapolatie van de aanmeldcurve → XGBoost-regressor, plus het ratio-model |
| **Individueel** | `i` | Individuele aanmelddata | Inschrijfkans per aanmelder (XGBoost-classifier), opgeteld en doorgetrokken met SARIMA |
| **Beide** | `b` | Beide | Ensemble van het cumulatieve en individuele spoor |

Naast voorspellen kun je met het `benchmark`-subcommando alternatieve modellen vergelijken op je eigen data:

```bash
studentprognose benchmark -d cwf               # backtest van het CWF-model
studentprognose benchmark -d c                 # vergelijk cumulatieve modellen
```

Zie de [documentatie](https://cedanl.github.io/studentprognose/aan-de-slag/#cli-referentie) voor alle vlaggen, configuratie, validatie-instellingen en uitgebreide voorbeelden, en [Benchmarks](https://cedanl.github.io/studentprognose/methodologie/benchmarks/) voor de modelvergelijking.

---

## 📁 Beschrijving van bestanden

### Input

| Bestand | Beschrijving |
|---------|-------------|
| **cumulative** | Aantal aanmeldingen per opleiding, herkomst, jaar, week en herinschrijving, verkregen via Studielink. Basis voor het CWF-model en het cumulatieve spoor (`SARIMA_cumulative`). |
| **student_count_first-years** | Werkelijk aantal eerstejaars studenten per jaar, opleiding en herkomst (uit de oktobertelling). Verplicht voor het CWF-model, de standaard. |
| **individual** | Individuele (voor)aanmeldingen per student. Alleen voor `-d i` en `-d b`: voedt het [individueel model](https://cedanl.github.io/studentprognose/methodologie/individueel/) (XGBoost classifier + SARIMA) en levert de `SARIMA_individual` voorspelling. |
| **latest** | Per opleiding, herkomst, jaar en week: aanmeldingen, voorspellingen en foutwaarden (MAE/MAPE). |
| **student_volume** | Werkelijk totaal aantal ingeschreven studenten per jaar, opleiding en herkomst (alleen nodig bij `-sy v`). |
| **weighted_ensemble** | Gewichten per model voor de ensemble-voorspelling (alleen `-d b`). |

### Output

Een standaardrun (CWF) schrijft `data/output/output_first-years_cwf.xlsx`. Per opleiding, herkomst en week vind je daar:

| Kolom | Betekenis |
|-------|-----------|
| **Prognose_cwf** | Verwachte eerstejaarsinstroom |
| **cwf_ondergrens** / **cwf_bovengrens** | 95%-predictie-interval rond de prognose |
| **cwf_betrouwbaarheid** | Groen, Oranje of Rood: hoe zwaar je op deze prognose kunt leunen |
| **cwf_vulgraad**, **cwf_ratiofactor** | Hoe ver de aanmeldingen zijn ten opzichte van eerdere jaren, en de factor waarmee ze zijn opgehoogd |

Met `--dashboard` komt er een interactief dashboard bij in `data/output/visualisations/cwf/`. De andere modellen schrijven `output_prelim_<spoor>.xlsx` en `output_first-years_<spoor>.xlsx` (`cumulatief`, `individueel` of `beide`) met hun eigen prognosekolommen; zie [Output lezen](https://cedanl.github.io/studentprognose/output-begrijpen/).

---

## 🏗️ Architectuur

### Pipeline executievolgorde

**Gedeelde stappen (alle modi):**

| Stap | Fase | Bestand |
|------|------|---------|
| 1 | CLI parsing | `cli.py` |
| 2 | Validatie ruwe data (skip met `--noetl`) | `data/validation` |
| 3 | ETL (skip met `--noetl`) | `data/etl` |
| 4 | Configuratie laden | `config.py` |
| 5 | Data laden | `data/loader` → `data/preprocessing/add_zero_weeks` |
| 6 | CI subset (indien `--ci`) | `utils/ci_subset` |

**Modus-specifieke stappen** (vervolgen op de gedeelde stappen):

| Stap | Fase | CWF (`-d cwf`) | Cumulative (`-d c`) | Individual (`-d i`) | Both (`-d b`) |
|------|------|----------------|---------------------|---------------------|---------------|
| 7 | Preprocessing | `strategies/cumulative` → `strategies/cwf` (vulgraad, herkomst *Onbekend*) | `strategies/cumulative` | `strategies/individual` | individual → cumulative |
| 8 | Filtering | `strategies/base` | `strategies/base` | `strategies/base` | `strategies/base` |
| 9 | Classificatie | — | — | `models/xgboost_classifier` | `models/xgboost_classifier` |
| 10 | Transformatie | — | — | `data/transforms` | `data/transforms` |
| 11 | SARIMA | — | `models/sarima` → `data/transforms` | `models/sarima` (individual) | `models/sarima` (both) |
| 12 | XGBoost regressor | — | `models/xgboost_regressor` | — | `models/xgboost_regressor` |
| 13 | Ratio model / CWF-model | `models/cwf` + `models/cwf_interval` (prognose, interval, label, NF-cap) | `models/ratio` | — | `models/ratio` |
| 14 | Postprocessing + Opslaan | `output/postprocessor` (geen ensemble) | `output/postprocessor` | `output/postprocessor` | `output/postprocessor` |

Zie [`doc/PIPELINE.md`](doc/PIPELINE.md) voor de gedetailleerde end-to-end pipeline (inclusief Mermaid-diagrammen). Voor een uitleg van het individueel spoor, zie [Individueel model](https://cedanl.github.io/studentprognose/methodologie/individueel/) in de methodologische documentatie.

---

## 📜 Licentie en bronvermelding

Studentprognose is uitgebracht onder de [MIT-licentie](LICENSE). Het CWF-model is gebaseerd op het model van Radboud Institutional Research (MIT-licentie); zie [`NOTICE`](NOTICE).

---

## 🤝 Bijdragen

Dit project wordt actief onderhouden door [CEDA](https://github.com/cedanl). Wil je bijdragen of meedenken? Sluit je aan bij de [werkgroep](https://edu.nl/6d69d).

## 🆘 Ondersteuning

Voor vragen of problemen:
- **GitHub Issues**: [Probleem melden](https://github.com/cedanl/studentprognose/issues)

---

<div align="center">
  <sub>Gebouwd met ❤️ door de <a href="https://github.com/cedanl">CEDANL</a> community</sub>
</div>


