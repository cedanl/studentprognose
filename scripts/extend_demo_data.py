"""Vul de synthetische demo-telbestanden aan tot week 40 t/m week 38.

In de oorspronkelijke demodata ontbraken aantallen onder de 21, waardoor
kleinere opleidingen pas halverwege de cyclus begonnen. De daling begon pas in
juni, terwijl aanmeldingen vanaf 1 mei worden omgezet in inschrijvingen. En
opleidingen stopten elk op een ander moment. Dit script vult per collegejaar aan:

* **Vóór de eerste stand** van een opleiding × herkomst: teruggerekend tot week
  40 met de groeicurve van dat jaar (minstens één aanmelding).
* **Na 1 mei**: de openstaande aanmeldingen dalen geleidelijk naar 0 in week 38.
  Omgezette aanmeldingen verdwijnen uit de telling en komen niet terug als
  status I: de ETL telt status V en I bij elkaar op, dus dan zou de lijn niet
  naar 0 gaan. Herinschrijvingen van ouderejaars (status I) blijven staan.

Aantallen t/m 1 mei veranderen niet. Nogmaals draaien geeft hetzelfde
resultaat. Alleen bedoeld voor de synthetische demodata, nooit voor echte
telbestanden:

    uv run python scripts/extend_demo_data.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
from pathlib import Path

import numpy as np
import pandas as pd

FIRST_WEEK = 40
PEAK_WEEK = 23
LAST_WEEK = 38

#: Vorm van de daling na 1 mei: 1 = rechte lijn, hoger = sneller aan het begin.
DECLINE_POWER = 1.5

_FILENAME = re.compile(r"telbestand_sl_(\d{8})_v\d+_(\d{4})\.csv$")
_COUNT = "Aantal"
_STAMP = "etl_ingestion_timestamp"
#: Eén reeks in de grafieken en modellen (annuleringen apart, zie ``_groups``).
_GROUP = [
    "Brincode", "Isatcode", "Type_HO", "Herkomst", "Hogerejaars", "Herinschrijving",
]


def cycle_dates(year: int) -> list[dt.date]:
    """Alle maandagen van week 40 (jaar ervoor) t/m week 38 van ``year``."""
    day = dt.date.fromisocalendar(year - 1, FIRST_WEEK, 1)
    last = dt.date.fromisocalendar(year, LAST_WEEK, 1)
    dates = []
    while day <= last:
        dates.append(day)
        day += dt.timedelta(weeks=1)
    return dates


def _read(folder: Path) -> tuple[dict[int, pd.DataFrame], list[str]]:
    """Lees alle telbestanden als tabel per jaar: rij = combinatie, kolom = datum."""
    frames: dict[int, list[pd.DataFrame]] = {}
    columns: list[str] = []
    for path in sorted(folder.glob("telbestand_sl_*.csv")):
        match = _FILENAME.search(path.name)
        if match is None:
            continue
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        columns = columns or list(frame.columns)
        frame["_date"] = dt.datetime.strptime(match[1], "%Y%m%d").date()
        frames.setdefault(int(match[2]), []).append(frame)
    keys = [c for c in columns if c not in (_COUNT, _STAMP)]
    wide = {}
    for year, parts in frames.items():
        data = pd.concat(parts, ignore_index=True)
        data[_COUNT] = data[_COUNT].astype(float)
        wide[year] = data.pivot(index=keys, columns="_date", values=_COUNT)
    return wide, columns


def _weekly_growth(values: np.ndarray) -> np.ndarray:
    """Groeifactor van week op week, over de combinaties die in beide weken bestaan."""
    growth = np.full(values.shape[1] - 1, np.nan)
    for i in range(len(growth)):
        both = ~np.isnan(values[:, i]) & ~np.isnan(values[:, i + 1])
        if both.any():
            growth[i] = values[both, i + 1].sum() / values[both, i].sum()
    return growth


def _groups(index: pd.MultiIndex) -> np.ndarray:
    """Groepsnummer per rij; annuleringen (status A) tellen als eigen groep."""
    frame = index.to_frame(index=False)
    cancelled = frame["Status"].eq("A")
    return frame.groupby([*(frame[c] for c in _GROUP), cancelled]).ngroup().to_numpy()


def extend_year(
    table: pd.DataFrame, year: int, late_growth: dict[int, float]
) -> pd.DataFrame:
    """Vul één collegejaar aan tot week 40 t/m week 38.

    Args:
        table: Combinaties × leverdatum, ``NaN`` waar een aantal ontbreekt.
        year: Collegejaar.
        late_growth: Groeifactor náár een week (weeknummer → factor), voor een
            jaar dat de piekweek nog niet heeft bereikt.

    Returns:
        De aangevulde tabel met een kolom voor elke week van de cyclus.
    """
    dates = cycle_dates(year)
    values = table.reindex(columns=dates).to_numpy(dtype=float, copy=True)
    peak = dates.index(dt.date.fromisocalendar(year, PEAK_WEEK, 1))
    growth = _weekly_growth(values[:, : peak + 1])

    # Lopend jaar: doorgroeien tot de piekweek. Alles na 1 mei wordt daarna
    # vervangen in decline_after_deadline.
    last = int(np.flatnonzero(~np.isnan(values[:, : peak + 1]).all(axis=0))[-1])
    level = values[:, last].copy()
    for i in range(last + 1, peak + 1):
        level = level * late_growth[dates[i].isocalendar().week]
        values[:, i] = np.maximum(np.rint(level), values[:, i - 1])
    values[:, peak + 1 :] = values[:, [peak]]

    # Beginweken zonder gegevens krijgen de groei van de eerst bekende week.
    known = np.flatnonzero(~np.isnan(growth))
    growth[: known[0]] = growth[known[0]]
    curve = np.concatenate([[1.0], np.cumprod(np.nan_to_num(growth, nan=1.0))])

    groups = _groups(table.index)
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        start = int(np.flatnonzero(~np.isnan(values[rows]).all(axis=0))[0])
        if start == 0:
            continue
        base = values[rows, start]
        largest = int(np.nanargmax(base))
        early = np.rint(base[:, None] * curve[None, :start] / curve[start])
        early[early < 1] = np.nan
        early[largest] = np.fmax(early[largest], 1)
        values[rows, :start] = early
    return pd.DataFrame(values, index=table.index, columns=dates)


def _deadline(dates: list[dt.date], year: int) -> int:
    """Positie van de laatste stand t/m 1 mei."""
    return max(i for i, day in enumerate(dates) if day <= dt.date(year, 5, 1))


def decline_after_deadline(table: pd.DataFrame, year: int) -> pd.DataFrame:
    """Laat de openstaande aanmeldingen na 1 mei geleidelijk naar 0 dalen.

    Nullen blijven als rij bestaan, zodat elke opleiding t/m week 38 doorloopt.
    Annuleringen en ingeschreven ouderejaars houden hun stand van 1 mei.
    """
    dates = list(table.columns)
    deadline = _deadline(dates, year)
    remaining = np.linspace(1, 0, len(dates) - deadline)[1:] ** DECLINE_POWER

    status = table.index.get_level_values("Status")
    higher_years = table.index.get_level_values("Hogerejaars") == "J"
    stays = (status == "A") | ((status == "I") & higher_years)
    base = table[dates[deadline]].to_numpy()[:, None]

    result = table.copy()
    result[dates[deadline + 1 :]] = np.where(
        stays[:, None], base, np.rint(base * remaining)
    )
    return result


def extend_folder(folder: Path) -> int:
    """Vul alle telbestanden in ``folder`` aan en vervang ze. Geeft het aantal bestanden."""
    tables, columns = _read(folder)
    if not tables:
        raise FileNotFoundError(f"Geen telbestanden gevonden in {folder}")

    # Groei richting de piekweek, gemiddeld over de jaren die zover komen.
    late: dict[int, list[float]] = {}
    for year, table in tables.items():
        dates = cycle_dates(year)
        peak = dates.index(dt.date.fromisocalendar(year, PEAK_WEEK, 1))
        growth = _weekly_growth(table.reindex(columns=dates).to_numpy(float)[:, : peak + 1])
        if not np.isnan(growth[-1]):
            for i in range(peak - 10, peak):
                late.setdefault(dates[i + 1].isocalendar().week, []).append(growth[i])
    late_growth = {week: float(np.mean(factors)) for week, factors in late.items()}

    # Eerst alles uitrekenen, dan pas de oude bestanden vervangen.
    extended = {
        year: decline_after_deadline(extend_year(table, year, late_growth), year)
        for year, table in sorted(tables.items())
    }
    for path in folder.glob("telbestand_sl_*.csv"):
        if _FILENAME.search(path.name):
            path.unlink()
    written = 0
    for year, table in extended.items():
        for number, day in enumerate(table.columns, start=1):
            snapshot = table[day].dropna().astype(int).rename(_COUNT).reset_index()
            snapshot[_STAMP] = day.isoformat()
            name = f"telbestand_sl_{day:%Y%m%d}_v{number:02d}_{year}.csv"
            snapshot[columns].to_csv(folder / name, index=False, lineterminator="\n")
            written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--folder",
        type=Path,
        default=Path("data/input_raw/telbestanden"),
        help="Map met de demo-telbestanden (default: data/input_raw/telbestanden)",
    )
    args = parser.parse_args()
    written = extend_folder(args.folder)
    print(f"{args.folder}: {written} bestanden geschreven")


if __name__ == "__main__":
    main()
