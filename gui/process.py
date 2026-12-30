"""Lokaliseren en samenstellen van CLI-aanroepen.

De GUI voert de bestaande ``studentprognose``-console-script uit via een
subprocess. Deze module is pure logica (geen NiceGUI) zodat ze getest kan worden;
het live streamen naar de UI gebeurt in :mod:`gui.components.log_stream`.
"""

from __future__ import annotations

import os
import shutil
import sys


def locate_cli() -> str:
    """Vind het pad naar de ``studentprognose``-console-script.

    Zoekt eerst naast de draaiende Python-interpreter (de venv-``bin``/``Scripts``),
    zodat de GUI en de CLI gegarandeerd dezelfde omgeving delen; valt terug op de
    ``PATH``.

    Returns:
        Absoluut pad naar het uitvoerbare bestand.

    Raises:
        FileNotFoundError: Als de console-script nergens gevonden wordt.
    """
    bindir = os.path.dirname(sys.executable)
    for name in ("studentprognose", "studentprognose.exe"):
        candidate = os.path.join(bindir, name)
        if os.path.isfile(candidate):
            return candidate

    found = shutil.which("studentprognose")
    if found:
        return found

    raise FileNotFoundError(
        "De 'studentprognose'-CLI is niet gevonden. Installeer het pakket in "
        "dezelfde omgeving als de GUI (bijv. `uv sync --extra gui`)."
    )


def build_run_args(
    *,
    years: str = "",
    weeks: str = "",
    noetl: bool = False,
    no_warnings: bool = False,
) -> list[str]:
    """Bouw de CLI-argumenten voor een voorspelling met het CWF-model.

    De GUI voorspelt altijd eerstejaars. ``--dashboard`` staat altijd aan, zodat het
    dashboard op Resultaten bij de laatste run hoort, en ``--yes`` ook: een subprocess
    kan geen vragen beantwoorden (#322).

    Args:
        years: Jaartallen, gescheiden door spaties (bijv. ``"2023 2024"``).
        weeks: Weken of reeksen (bijv. ``"6 10:14"``); leeg = de huidige week.
        noetl: Sla inlezen en controleren over.
        no_warnings: Onderdruk UserWarnings.

    Returns:
        De argumentenlijst ná ``studentprognose``.
    """
    args = ["-d", "cwf", "-sy", "f"]
    if years.strip():
        args += ["-y", *years.split()]
    if weeks.strip():
        args += ["-w", *weeks.split()]
    if noetl:
        args.append("--noetl")
    args.append("--dashboard")
    if no_warnings:
        args.append("--no-warnings")
    args.append("--yes")
    return args


def preview_command(args: list[str]) -> str:
    """Bouw een leesbare weergave van het commando voor de UI-preview.

    Args:
        args: Argumenten ná ``studentprognose`` (bijv. ``["-d", "cwf", "-w", "6"]``).

    Returns:
        Een string zoals ``studentprognose -d cwf -w 6``.
    """
    parts = ["studentprognose", *args]
    return " ".join(parts)


#: Markeringen in de CLI-uitvoer van problemen die zonder ``--yes`` de run
#: hadden gestopt (hard stop) of een vraag hadden gesteld (soft-validatie).
#: De hard stop komt als Python-warning binnen ("...: UserWarning: [--yes] ...");
#: op die volledige vorm matchen voorkomt dat de bronregel die Python eronder
#: print (``warnings.warn(f"[--yes] {msg}", ...)``) als melding meetelt.
_OVERRIDE_MARKERS = ("UserWarning: [--yes] ", "[PROBLEEM] ")


def overridden_problems(lines: list[str]) -> list[str]:
    """Vind validatieproblemen die de GUI via ``--yes`` heeft overgeslagen.

    De GUI draait altijd met ``--yes`` (er is geen interactieve invoer). Een
    hard stop of validatievraag wordt dan een regel in de log. Deze functie
    haalt die regels eruit, zodat de GUI ze na een geslaagde run zichtbaar kan
    maken in plaats van stil "Geslaagd" te tonen (#322).

    Args:
        lines: Uitvoerregels van de CLI (stdout + stderr).

    Returns:
        De meldingen zonder markering, uniek en in volgorde van voorkomen.
    """
    found: list[str] = []
    for line in lines:
        for marker in _OVERRIDE_MARKERS:
            idx = line.find(marker)
            if idx != -1:
                msg = line[idx + len(marker):].strip()
                if msg and msg not in found:
                    found.append(msg)
                break
    return found
