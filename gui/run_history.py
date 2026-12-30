"""Rungeschiedenis: vind eerdere tmp-projectruns met outputbestanden.

Scant de ``tmp/``-map voor ``studentprognose{YYYYMMDDHHMMSS}``-directories die
outputbestanden bevatten. Gebruikt door de uitvoerpagina om een run-dropdown aan
te bieden zonder de globale sessiestate te wijzigen.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime

_STAMP_RE = re.compile(r"studentprognose(\d{14})$")
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TMP_ROOT = os.path.join(_REPO_ROOT, "tmp")

_NL_MAANDEN = [
    "jan", "feb", "mrt", "apr", "mei", "jun",
    "jul", "aug", "sep", "okt", "nov", "dec",
]


@dataclass(frozen=True)
class RunEntry:
    """Metadata van één historische run."""

    output_dir: str
    timestamp: datetime
    n_files: int

    @property
    def label(self) -> str:
        """Datum en tijd waarop het project is gemaakt."""
        dag = self.timestamp.day
        maand = _NL_MAANDEN[self.timestamp.month - 1]
        jaar = self.timestamp.year
        tijd = self.timestamp.strftime("%H:%M")
        return f"{dag} {maand} {jaar}, {tijd}"


def find_historical_runs(
    exclude_dir: str | None = None, root: str | None = None
) -> list[RunEntry]:
    """Zoek tmp-runs met outputbestanden, nieuwste eerst.

    Args:
        exclude_dir: Projectmap die overgeslagen wordt (de actieve run).
        root: Map om te doorzoeken. Standaard ``tmp/`` in de repo; in de
            gehoste versie (#350) de projectmap van de gebruiker, zodat je
            alleen je eigen eerdere runs ziet.

    Returns:
        Lijst van :class:`RunEntry`, gesorteerd op timestamp aflopend.
    """
    scan_root = _TMP_ROOT if root is None else root
    if not os.path.isdir(scan_root):
        return []

    from gui import results_io  # lokale import vermijdt circulaire dependencies

    exclude_real = os.path.realpath(exclude_dir) if exclude_dir else None
    entries: list[RunEntry] = []

    for name in os.listdir(scan_root):
        full = os.path.join(scan_root, name)
        if not os.path.isdir(full):
            continue
        if exclude_real and os.path.realpath(full) == exclude_real:
            continue
        ts = _parse_stamp(name)
        if ts is None:
            continue
        output_dir = os.path.join(full, "data", "output")
        files = results_io.find_output_files(output_dir)
        if not files:
            continue
        entries.append(
            RunEntry(output_dir=output_dir, timestamp=ts, n_files=len(files))
        )

    entries.sort(key=lambda e: e.timestamp, reverse=True)
    return entries


def created_at(project_dir: str) -> datetime | None:
    """Wanneer een project is gemaakt, afgeleid uit de mapnaam."""
    return _parse_stamp(os.path.basename(project_dir))


def _parse_stamp(name: str) -> datetime | None:
    m = _STAMP_RE.match(name)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y%m%d%H%M%S")
    except ValueError:
        return None
