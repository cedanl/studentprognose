"""Paginatest voor Resultaten met NiceGUI's gesimuleerde browser (#355).

Draait in een eigen proces: de simulatie zet de globale NiceGUI-app terug en zou
anders de andere GUI-tests kunnen beïnvloeden.
"""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

_SCRIPT = '''
import asyncio, io, os, sys, zipfile
from nicegui import ui
from nicegui.storage import Storage
from nicegui.testing.user_simulation import user_simulation
Storage.clear = lambda self: None

def table(user):
    return next(iter(user.find(ui.table).elements))

def slider(user):
    return next(iter(user.find(ui.slider).elements))

def select(user, label):
    found = [e for e in user.find(ui.select).elements if e.props.get("label") == label]
    return found[0]

async def main(project):
    async with user_simulation(main_file=os.path.join(sys.argv[2], "gui", "app.py")) as user:
        from gui.pages import run as run_page
        from gui.state import STATE, user_settings
        STATE.project_dir = project
        await user.open("/output")
        # Laatste jaar en laatste week, elke combinatie één keer.
        assert {(r["jaar"], r["week"]) for r in table(user).rows} == {(2025, 10)}
        assert len(table(user).rows) == 2
        await user.should_see("Totale voorspelling")
        await user.should_see("2025 · wk 10")
        await user.should_see("Hoe lees je de marge, het label en de MAPE?")
        await user.should_not_see("Delen met CEDA")
        await user.should_not_see("Vergelijk met vorige run")
        await user.should_not_see("De demo is klaar")

        # Filter blijft staan als je een ander jaar kiest.
        select(user, "Herkomst").set_value("NL")
        assert len(table(user).rows) == 1
        select(user, "Collegejaar").set_value(2024)
        await user.should_see("2024 · wk 10")
        assert [(r["jaar"], r["herkomst"]) for r in table(user).rows] == [(2024, "NL")]
        # De schuif loopt langs de weken; grafiek en tabel gaan mee.
        slider(user).set_value(0)
        await user.should_see("2024 · wk 6")
        assert {r["week"] for r in table(user).rows} == {6}
        # 2025 heeft geen week 6: dan de laatste week van dat jaar.
        select(user, "Collegejaar").set_value(2025)
        await user.should_see("2025 · wk 10")
        assert len(user.find(ui.echart).elements) == 1  # één week: geen seizoensgrafiek

        # Afspelen vanaf het eind begint opnieuw en stopt op de laatste week.
        select(user, "Collegejaar").set_value(2024)
        assert slider(user).value == 1
        play = next(b for b in user.find(ui.button).elements if b.props.get("aria-label") == "Speel het seizoen af")
        with play:
            for listener in list(play._event_listeners.values()):
                if listener.type == "click":
                    listener.handler(None)
        assert slider(user).value == 0
        await user.should_see("2024 · wk 6")
        await asyncio.sleep(2)
        await user.should_see("2024 · wk 10")
        assert play.props["icon"] == "play_arrow"

        # Lokaal downloaden (geen eigen opslagplek per gebruiker).
        assert STATE.root is None
        user.find("Download uitkomsten").click()
        download = await user.download.next(timeout=10)
        with zipfile.ZipFile(io.BytesIO(download.content)) as zf:
            assert zf.namelist() == ["output_first-years_cwf.xlsx"]

        # Vervolgstappen, alleen bij het demoproject.
        STATE.demo_dir = project
        await user.open("/output")
        await user.should_see("De demo is klaar")
        user.find("Naar Uitvoeren").click()
        stored = user_settings()[run_page._STORAGE_KEY]
        assert (stored["dataset"], stored["years"], stored["weeks"]) == ("CWF", [2026], "6 10 14 18")
    print("GESLAAGD")

asyncio.run(main(sys.argv[1]))
'''


def _output() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Croho groepeernaam": 56604,
                "Opleidingsnaam": "B Psychologie",
                "Herkomst": origin,
                "Examentype": "Bachelor",
                "Collegejaar": year,
                "Weeknummer": week,
                "Prognose_cwf": 100,
                "cwf_ondergrens": 80,
                "cwf_bovengrens": 120,
                "cwf_betrouwbaarheid": "Oranje",
                "cwf_vulgraad": 0.5,
                "Aantal_studenten": 90,
                "MAPE_Prognose_cwf": 0.11,
            }
            for year, week in ((2024, 6), (2024, 10), (2025, 10))
            for origin in ("NL", "EER")
        ]
    )


def test_output_page_choices_filters_download_and_demo(tmp_path):
    project = tmp_path / "project"
    (project / "data" / "output").mkdir(parents=True)
    (project / "configuration").mkdir()
    (project / "configuration" / "configuration.json").write_text("{}")
    _output().to_excel(
        project / "data" / "output" / "output_first-years_cwf.xlsx", index=False
    )
    script = tmp_path / "page.py"
    script.write_text(_SCRIPT, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("STUDENTPROGNOSE_GUI")}
    env.update(
        PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "src")]),
        NICEGUI_STORAGE_PATH=str(tmp_path / ".nicegui"),
        PYTHONIOENCODING="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(script), str(project), str(ROOT)],
        capture_output=True, text=True, encoding="utf-8", env=env, timeout=120, cwd=tmp_path,
    )
    assert result.returncode == 0 and "GESLAAGD" in result.stdout, (
        result.stdout + result.stderr
    )
