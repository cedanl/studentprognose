"""Uitkomst van de benchmark samenvatten (pure logica, geen NiceGUI).

``studentprognose benchmark -d cwf`` voorspelt afgeronde jaren opnieuw, met alleen de
kennis van toen, en schrijft per jaar × opleiding × herkomst × examentype één rij.
"""

from __future__ import annotations

import os

import pandas as pd

from gui import results_io

#: Bestand dat de benchmark in de uitvoermap zet.
FILENAME = "benchmark_cwf.csv"


def _rows(frame: pd.DataFrame) -> list[dict]:
    """Zet de rijen om naar het formaat van :func:`gui.results_io.error_share`."""

    def numbers(column: str) -> list[float | None]:
        if column not in frame.columns:
            return [None] * len(frame)
        values = pd.to_numeric(frame[column], errors="coerce")
        return [None if pd.isna(v) else float(v) for v in values]

    fields = {
        "werkelijk": "Aantal_studenten",
        "voorspelling": "Prognose_cwf",
        "vorig_jaar": "Naief_vorig_jaar",
        "ondergrens": "cwf_ondergrens",
        "bovengrens": "cwf_bovengrens",
    }
    columns = {name: numbers(column) for name, column in fields.items()}
    return [dict(zip(columns, values)) for values in zip(*columns.values())]


def _inside(rows: list[dict]) -> float | None:
    """Deel van de rijen waarvan de werkelijke instroom binnen de marge viel."""
    known = [
        r for r in rows if None not in (r["werkelijk"], r["ondergrens"], r["bovengrens"])
    ]
    if not known:
        return None
    return sum(r["ondergrens"] <= r["werkelijk"] <= r["bovengrens"] for r in known) / len(known)


def summary(frame: pd.DataFrame) -> dict | None:
    """Vat de benchmark samen, in totaal en per jaar.

    Args:
        frame: De inhoud van :data:`FILENAME`.

    Returns:
        ``week``, ``model``, ``vorig_jaar`` en ``binnen_marge`` (fracties) en ``jaren``:
        dezelfde velden per testjaar. ``None`` als er niets te vergelijken is.
    """
    if "test_year" not in frame.columns:
        return None

    def measure(part: pd.DataFrame) -> dict:
        rows = _rows(part)
        return {
            "model": results_io.error_share(rows),
            "vorig_jaar": results_io.error_share(rows, "vorig_jaar"),
            "binnen_marge": _inside(rows),
        }

    total = measure(frame)
    if total["model"] is None:
        return None
    years = [
        {"jaar": int(year), **measure(part)} for year, part in frame.groupby("test_year")
    ]
    weeks = frame["Weeknummer"].dropna().unique() if "Weeknummer" in frame.columns else []
    return {
        **total,
        "week": int(weeks[0]) if len(weeks) == 1 else None,
        "jaren": [y for y in years if y["model"] is not None],
    }


def load_summary(output_dir: str | None) -> dict | None:
    """Samenvatting van de laatste benchmark van een project, of ``None``."""
    path = os.path.join(output_dir or "", FILENAME)
    if not os.path.isfile(path):
        return None
    try:
        return summary(pd.read_csv(path))
    except (OSError, ValueError, KeyError):
        return None
