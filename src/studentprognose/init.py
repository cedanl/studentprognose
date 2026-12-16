"""studentprognose init — scaffold a new project directory."""

import os
import sys
import urllib.request
import zipfile
from importlib.resources import files

from tqdm import tqdm


_DEMO_DATA_URL = (
    "https://github.com/cedanl/studentprognose"
    "/releases/latest/download/demo-data.zip"
)

_INPUT_RAW_README = """\
# data/input_raw

Plaats hier je ruwe Studielink-exportbestanden:

| Bestand/map | Beschrijving |
|---|---|
| `telbestanden/` | Wekelijkse Studielink-telbestanden (default: `telbestandY<jaar>W<week>.csv`, instelbaar via `telbestand_filename_patterns`) |
| `oktober_bestand.xlsx` | Oktobertelling studenten (eigen levering instelling) — nodig voor het CWF-model, de standaard |
| `individuele_aanmelddata.csv` | Individuele vooraanmeldingen per student — alleen voor `-d i` en `-d b` |

Draai daarna `studentprognose` om de ETL te starten en voorspellingen te genereren.
"""

_NEXT_STEPS_DEMO = """\
Demodata staat in data/input_raw/. Draai nu:

  studentprognose -y 2024 -w 6      # CWF-model (standaard), collegejaar 2024, week 6

Of met een dashboard:

  studentprognose -y 2024 -w 6 --dashboard

Je krijgt per opleiding een prognose met een bandbreedte en een
betrouwbaarheidslabel (output_first-years_cwf.xlsx).

De demodata bevat ook individuele aanmelddata, dus de andere sporen werken
ook: -d c (cumulatief), -d i (individueel) en -d b (beide).
Zie: https://cedanl.github.io/studentprognose/snelstart/
"""

_NEXT_STEPS_DEMO_CUMULATIVE = """\
Demodata staat in data/input_raw/. Draai nu:

  studentprognose -y 2024 -w 6      # CWF-model (standaard), collegejaar 2024, week 6

Of met een dashboard:

  studentprognose -y 2024 -w 6 --dashboard

Deze demodata bevat geen individuele aanmelddata; naast het CWF-model werkt
dus ook -d c (cumulatief). Voor het individuele spoor (-d i of -d b) heb je
eigen individuele aanmelddata nodig.
Zie: https://cedanl.github.io/studentprognose/snelstart/
"""

_INDIVIDUAL_DEMO_FILE = "individuele_aanmelddata.csv"

_NEXT_STEPS_OWN = """\
Volgende stappen:

  1. Plaats je telbestanden in:     data/input_raw/telbestanden/
                                    (default-naam: telbestandY<jaar>W<week>.csv;
                                     overschrijf via telbestand_filename_patterns
                                     als je instelling een andere conventie gebruikt)
  2. Plaats je oktobertelling in:   data/input_raw/oktober_bestand.xlsx
                                    (eigen levering instelling; de werkelijke
                                     instroom van eerdere jaren, waar het
                                     CWF-model van leert)
  3. Optioneel — individuele data:  data/input_raw/individuele_aanmelddata.csv
                                    (alleen voor -d i en -d b)

  Draaien:
    studentprognose -w <week> -y <jaar>          # CWF-model met interval en label
    studentprognose -w <week> -y <jaar> -d c     # cumulatief spoor (ook oktobertelling nodig)
    studentprognose -w <week> -y <jaar> -d i     # individueel spoor (geen oktobertelling nodig)

  Voor geautomatiseerde runs (cron, taakplanner):
    studentprognose -w <week> -y <jaar> --yes

  Afwijkende kolomnamen in je Studielink-export?
  Voeg een "columns"-blok toe aan configuration/configuration.json.
  Zie: https://cedanl.github.io/studentprognose/configuratie/
"""


def _ask_demo() -> bool:
    """Vraag of de gebruiker demodata wil downloaden. Retourneert False als stdin geen TTY is."""
    if not sys.stdin.isatty():
        return False
    try:
        antwoord = input(
            "\nWil je demodata downloaden om direct te starten? (6 MB, ~10 sec) [j/n]: "
        ).strip().lower()
        return antwoord in ("j", "ja", "y", "yes")
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def _download_demo(cwd: str) -> bool:
    """Download en extraheer demo-data.zip naar data/input_raw/. Retourneert True bij succes."""
    zip_path = os.path.join(cwd, "_demo_data_tmp.zip")
    extract_to = os.path.join(cwd, "data", "input_raw")

    try:
        print("  Downloaden...", flush=True)
        with tqdm(
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            miniters=1,
            desc="  demo-data.zip",
            file=sys.stdout,
        ) as t:
            def _hook(block_num, block_size, total_size):
                if total_size > 0:
                    t.total = total_size
                t.update(block_size)

            urllib.request.urlretrieve(_DEMO_DATA_URL, zip_path, _hook)

        print("  Uitpakken...", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_to)

        print("  Demodata geïnstalleerd in data/input_raw/ ✓")
        return True

    except Exception as exc:
        print(f"\n  Downloaden mislukt: {exc}")
        print(f"  Download handmatig via:\n  {_DEMO_DATA_URL}")
        return False

    finally:
        if os.path.exists(zip_path):
            os.remove(zip_path)


def _demo_next_steps(cwd: str) -> str:
    """Kies de vervolgstappen op basis van de daadwerkelijk gedownloade demodata.

    Oudere releases leveren een demo-data.zip zonder individuele aanmelddata;
    dan verwijzen we alleen naar het cumulatieve spoor.

    Args:
        cwd: Projectmap waarin `init` draait.

    Returns:
        De tekst met vervolgstappen.
    """
    individual = os.path.join(cwd, "data", "input_raw", _INDIVIDUAL_DEMO_FILE)
    if os.path.exists(individual):
        return _NEXT_STEPS_DEMO
    return _NEXT_STEPS_DEMO_CUMULATIVE


def run_init():
    cwd = os.getcwd()

    dirs = [
        os.path.join(cwd, "configuration", "filtering"),
        os.path.join(cwd, "data", "input"),
        os.path.join(cwd, "data", "input_raw", "telbestanden"),
        os.path.join(cwd, "data", "output"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)

    config_path = os.path.join(cwd, "configuration", "configuration.json")
    if not os.path.exists(config_path):
        content = files("studentprognose.configuration").joinpath("configuration.json").read_text(encoding="utf-8")
        with open(config_path, "w", encoding="utf-8") as f:
            f.write(content)
        print("  Aangemaakt: configuration/configuration.json")
    else:
        print("  Overgeslagen: configuration/configuration.json (bestaat al)")

    filtering_path = os.path.join(cwd, "configuration", "filtering", "base.json")
    if not os.path.exists(filtering_path):
        content = files("studentprognose.configuration.filtering").joinpath("base.json").read_text(encoding="utf-8")
        with open(filtering_path, "w", encoding="utf-8") as f:
            f.write(content)
        print("  Aangemaakt: configuration/filtering/base.json")
    else:
        print("  Overgeslagen: configuration/filtering/base.json (bestaat al)")

    readme_path = os.path.join(cwd, "data", "input_raw", "README.md")
    if not os.path.exists(readme_path):
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(_INPUT_RAW_README)
        print("  Aangemaakt: data/input_raw/README.md")

    # Toestemming voor foutmeldingen (#336): alleen interactief en alleen als
    # het project nog geen keuze heeft. Zonder keuze wordt niets verstuurd.
    from studentprognose.error_reporting import maybe_ask_consent

    maybe_ask_consent(config_path)

    demo_downloaded = False
    if _ask_demo():
        demo_downloaded = _download_demo(cwd)

    print()
    if demo_downloaded:
        print(_demo_next_steps(cwd))
    else:
        print(_NEXT_STEPS_OWN)
