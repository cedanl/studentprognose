"""De lopende voorspelling per gebruiker, zichtbaar vanaf elke pagina.

Een run is een subprocess op de server en loopt door als je naar een andere pagina
gaat. Deze module onthoudt daarom per gebruiker welke run er loopt, met de uitvoer tot
nu toe. Zo kan elke pagina de voortgang tonen, de run stoppen en voorkomen dat er een
tweede naast start. Pure logica (geen NiceGUI).
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

#: Fasen van de pipeline: (weergavenaam, voortgang bij de start, tekst in de uitvoer).
PHASES: list[tuple[str, float, str]] = [
    ("Configuratie laden", 0.06, "Loading configuration"),
    ("Data laden", 0.22, "Loading data"),
    ("Voorbereiden", 0.42, "Preprocessing"),
    ("Voorspellen", 0.64, "Predicting first-years"),
    ("Opslaan", 0.85, "Saving output"),
    ("Dashboards maken", 0.97, "Generating dashboards"),
]

#: Voortgangsregel van de pipeline per voorspelmoment (jaar-week).
_MOMENT = re.compile(r"Predicting first-years: (\d{4})-(\d{1,2})")

#: Sleutel van de enige gebruiker als de GUI lokaal draait.
LOCAL_OWNER = "lokaal"

#: Zo lang (seconden) blijft een wachtende run in de rij zonder dat er nog een pagina
#: van de gebruiker open is.
ABSENT_AFTER_S = 60


def phase_of(line: str) -> int | None:
    """Volgnummer van de fase die met deze uitvoerregel begint, of ``None``."""
    return next((i for i, (_n, _p, marker) in enumerate(PHASES) if marker in line), None)


def moment_of(line: str) -> tuple[int, int] | None:
    """``(jaar, week)`` als deze regel een nieuw voorspelmoment aankondigt."""
    match = _MOMENT.search(line)
    return (int(match[1]), int(match[2])) if match else None


@dataclass
class ActiveRun:
    """Eén run van een gebruiker, van wachtrij tot uitkomst.

    Attributes:
        owner: Gebruiker (lokaal: :data:`LOCAL_OWNER`).
        project_dir: Project waarin de run draait.
        stop: Stopt de run of het wachten in de rij.
        is_prediction: False voor een benchmark; die heeft geen vaste fasen.
        state: ``waiting``, ``running``, ``success``, ``failed`` of ``stopped``.
        position: Plek in de wachtrij, zolang de run wacht.
        shown_in: Pagina's (client-id's) die de voortgang zelf al tonen.
    """

    owner: str
    project_dir: str
    stop: Callable[[], None]
    is_prediction: bool = True
    state: str = "running"
    position: int | None = None
    started: float = field(default_factory=time.time)
    ended: float | None = None
    last_seen: float = field(default_factory=time.time)
    lines: list[str] = field(default_factory=list)
    phase: int = -1
    shown_in: set[str] = field(default_factory=set)
    dismissed: bool = False

    @property
    def busy(self) -> bool:
        """True zolang de run draait of wacht."""
        return self.state in ("waiting", "running")

    @property
    def phase_label(self) -> str:
        """Wat de run nu doet, in gewone taal."""
        if self.state == "waiting":
            return f"In de wachtrij, plek {self.position}" if self.position else "In de wachtrij"
        if not self.is_prediction:
            return "Benchmark draait"
        return "Starten" if self.phase < 0 else PHASES[self.phase][0]

    @property
    def absent(self) -> bool:
        """True als de gebruiker al een tijd geen pagina meer open heeft."""
        return time.time() - self.last_seen > ABSENT_AFTER_S

    def add_line(self, line: str) -> None:
        """Bewaar een uitvoerregel en werk de fase bij."""
        self.lines.append(line)
        phase = phase_of(line)
        if phase is not None:
            self.phase = max(self.phase, phase)

    def finish(self, state: str) -> None:
        """Leg de uitkomst vast."""
        self.state = state
        self.ended = time.time()


_RUNS: dict[str, ActiveRun] = {}


def owner_key() -> str:
    """Sleutel van de huidige gebruiker."""
    from gui.auth import current_user

    return current_user() or LOCAL_OWNER


def get(owner: str) -> ActiveRun | None:
    """De laatste run van deze gebruiker (ook als die al klaar is)."""
    return _RUNS.get(owner)


def busy(owner: str) -> ActiveRun | None:
    """De run die nu draait of wacht, of ``None``."""
    run = _RUNS.get(owner)
    return run if run is not None and run.busy else None


def register(run: ActiveRun) -> ActiveRun:
    """Maak ``run`` de actieve run van zijn eigenaar."""
    _RUNS[run.owner] = run
    return run


def clear() -> None:
    """Vergeet alle runs (voor tests)."""
    _RUNS.clear()
