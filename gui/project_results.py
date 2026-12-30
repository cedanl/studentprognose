"""Uitvoer van één project, klaar om te tonen: Resultaten, het spel en het A4.

Leest het outputbestand, de configuratie en de werkelijke instroom van eerdere jaren.
Pure logica (geen NiceGUI).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

from gui import applicant_curve, config_io, hosting, results_io
from studentprognose.config import get_final_academic_week, load_defaults
from studentprognose.models.cwf import CWFParams

_COUNTS_KEY = "path_student_count_first-years"
_COUNT_COLUMNS = ["Collegejaar", "Croho groepeernaam", "Herkomst", "Examentype"]


@dataclass
class ProjectResults:
    """Ingelezen uitvoer van een run.

    Attributes:
        path: Het outputbestand.
        config: Projectconfiguratie (leeg als die ontbreekt).
        params: CWF-instellingen, voor de grenzen van de labels.
        df: De uitvoer zelf.
        moments: Voorspelde jaren met per jaar de weken.
        intake: Werkelijke instroom, zie :func:`known_intake`.
    """

    path: str
    config: dict
    params: CWFParams
    df: pd.DataFrame
    moments: dict[int, list[int]]
    intake: dict[tuple, float]

    def rows(self, year: int, week: int) -> list[dict]:
        """Rijen van één voorspelmoment."""
        frame = results_io.select_moment(self.df, year, week)
        return results_io.programme_rows(frame, self.intake)


def project_config(output_path: str) -> dict:
    """Configuratie van het project bij een outputbestand (leeg als die ontbreekt)."""
    project = applicant_curve.project_dir_of(os.path.dirname(output_path))
    try:
        return config_io.load_config(
            os.path.join(project, "configuration", "configuration.json")
        )
    except (OSError, ValueError):
        return {}


def known_intake(output_path: str, config: dict) -> dict[tuple, float]:
    """Werkelijke instroom per ``(jaar, opleiding, herkomst, examentype)``.

    Leest het studentaantallenbestand dat elke run maakt. Ontbreekt het of is het
    onleesbaar, dan is het resultaat leeg; de vergelijking met vorig jaar vervalt dan.
    """
    project = applicant_curve.project_dir_of(os.path.dirname(output_path))
    rel = (config.get("paths") or {}).get(_COUNTS_KEY) or load_defaults()["paths"][_COUNTS_KEY]
    path = os.path.join(project, rel)
    if hosting.is_hosted() and not hosting.is_within(path, project):
        return {}
    try:
        return _read_counts(path, os.stat(path).st_mtime_ns)
    except (OSError, ValueError, KeyError):
        return {}


@lru_cache(maxsize=16)
def _read_counts(path: str, _mtime: int) -> dict[tuple, float]:
    counts = pd.read_excel(path, engine="openpyxl")
    totals = counts.groupby(_COUNT_COLUMNS)["Aantal_studenten"].sum()
    return {
        (int(year), str(programme), str(origin), str(exam)): float(n)
        for (year, programme, origin, exam), n in totals.items()
    }


def load(path: str) -> ProjectResults:
    """Lees een outputbestand met alles wat erbij hoort.

    Raises:
        Exception: Als het outputbestand zelf niet te lezen is.
    """
    config = project_config(path)
    df = results_io.load_output(path)
    return ProjectResults(
        path=path,
        config=config,
        params=CWFParams.from_config(config),
        df=df,
        moments=results_io.prediction_moments(df, get_final_academic_week(config)),
        intake=known_intake(path, config),
    )
