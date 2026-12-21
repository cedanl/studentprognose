"""Tests voor scripts.extend_demo_data."""

import datetime as dt
from pathlib import Path

import pandas as pd

from scripts.extend_demo_data import cycle_dates, extend_folder

_ROW = {
    "HBO_WO": "W", "Brincode": "21PK", "Brin_volgnr": "0", "Isatcode": "50700",
    "Type_HO": "B", "Herkomst": "N", "Status": "V", "Hogerejaars": "N",
    "Herinschrijving": "N", "meercode_V": "1", "meercode_A": "0",
}


def _write(
    folder: Path, year: int, counts: dict[dt.date, int], **overrides: str
) -> None:
    for number, (day, count) in enumerate(counts.items(), start=1):
        row = {**_ROW, **overrides, "Aantal": count, "etl_ingestion_timestamp": day.isoformat()}
        name = f"telbestand_sl_{day:%Y%m%d}_v{number:02d}_{year}.csv"
        pd.DataFrame([row]).to_csv(folder / name, index=False)


def _counts(folder: Path, year: int, status: str) -> dict[dt.date, int]:
    """Aantal per leverdatum voor één status (0 als de rij ontbreekt)."""
    counts = {}
    for path in folder.glob(f"*_{year}.csv"):
        frame = pd.read_csv(path)
        day = dt.datetime.strptime(path.name.split("_")[2], "%Y%m%d").date()
        counts[day] = int(frame.loc[frame["Status"] == status, "Aantal"].sum())
    return dict(sorted(counts.items()))


def _week(year: int, week: int) -> dt.date:
    return dt.date.fromisocalendar(year, week, 1)


def test_cycle_runs_from_week_40_to_38():
    for year in range(2020, 2027):
        dates = cycle_dates(year)
        assert dates[0] == _week(year - 1, 40)
        assert dates[-1] == _week(year, 38)


def test_fills_early_weeks_and_keeps_counts_until_first_of_may(tmp_path):
    _write(tmp_path, 2024, {_week(2024, w): 100 + w for w in range(2, 24)})

    extend_folder(tmp_path)

    applied = _counts(tmp_path, 2024, "V")
    assert list(applied) == cycle_dates(2024)
    for week in range(2, 19):  # week 18 van 2024 begint op 29 april
        assert applied[_week(2024, week)] == 100 + week
    early = [n for day, n in applied.items() if day < _week(2024, 2)]
    assert min(early) >= 1
    assert early == sorted(early) and early[-1] <= 102


def test_applications_decline_gradually_to_zero_after_first_of_may(tmp_path):
    _write(tmp_path, 2024, {_week(2024, w): 1000 for w in range(2, 24)})

    extend_folder(tmp_path)

    counts = _counts(tmp_path, 2024, "V")
    late = [n for day, n in counts.items() if day >= dt.date(2024, 4, 29)]
    assert late[0] == 1000
    assert late[-1] == 0 and late[-2] > 0
    steps = [a - b for a, b in zip(late, late[1:])]
    assert min(steps) > 0 and max(steps) < 100  # geleidelijk, zonder sprong
    # De rij blijft bestaan als het aantal 0 is.
    assert len(pd.read_csv(next(tmp_path.glob("*_20240916_*.csv")))) == 1


def test_cancellations_and_higher_years_enrolments_do_not_decline(tmp_path):
    counts = {_week(2024, w): 50 for w in range(2, 24)}
    for name, row in {
        "a": {"Status": "A"},
        "i": {"Status": "I", "Hogerejaars": "J"},
    }.items():
        folder = tmp_path / name
        folder.mkdir()
        _write(folder, 2024, counts, **row)
        extend_folder(folder)
        assert _counts(folder, 2024, row["Status"])[_week(2024, 38)] == 50


def test_running_year_and_rerun_changes_nothing(tmp_path):
    _write(tmp_path, 2024, {_week(2024, w): 10 * w for w in range(2, 24)})
    _write(tmp_path, 2025, {_week(2025, w): 10 * w for w in range(2, 22)})

    extend_folder(tmp_path)
    first = {f.name: f.read_bytes() for f in tmp_path.iterdir()}
    running = _counts(tmp_path, 2025, "V")
    assert list(running) == cycle_dates(2025)
    assert running[_week(2025, 18)] == 180 and running[_week(2025, 38)] == 0

    extend_folder(tmp_path)
    assert {f.name: f.read_bytes() for f in tmp_path.iterdir()} == first
