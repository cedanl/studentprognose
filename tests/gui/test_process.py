"""Tests voor gui.process — CLI-locator en commando-preview."""

import datetime
import os

import pytest

from gui.pages import run
from gui.process import build_run_args, locate_cli, preview_command


def test_locate_cli_finds_console_script():
    # Draait in de venv waar studentprognose geïnstalleerd is.
    path = locate_cli()
    assert os.path.isfile(path)
    assert "studentprognose" in os.path.basename(path)


def test_preview_command_formats_readable():
    assert preview_command(["-d", "c", "-w", "6"]) == "studentprognose -d c -w 6"
    assert preview_command(["init"]) == "studentprognose init"
    assert preview_command([]) == "studentprognose"


def test_build_run_args_defaults():
    """De GUI voorspelt altijd eerstejaars met het CWF-model, met dashboard (#322)."""
    assert build_run_args() == ["-d", "cwf", "-sy", "f", "--dashboard", "--yes"]


def test_build_run_args_full():
    args = build_run_args(years="2023 2024", weeks="6 10:14", noetl=True, no_warnings=True)
    assert args == [
        "-d", "cwf", "-sy", "f", "-y", "2023", "2024", "-w", "6", "10:14",
        "--noetl", "--dashboard", "--no-warnings", "--yes",
    ]


def test_run_args_are_accepted_by_the_cli(monkeypatch):
    from studentprognose.cli import parse_args

    args = build_run_args(years="2024", weeks="6 10:11")
    parsed = parse_args(["studentprognose", *args])
    assert parsed.weeks == [6, 10, 11] and parsed.years == [2024]


@pytest.mark.parametrize("raw", ["", "6", "6 10 20", "1:38", "6 10:14"])
def test_validate_weeks_accepts(raw):
    assert run._validate_weeks(raw) is None


@pytest.mark.parametrize("raw", ["0", "53", "abc", "10:6", "1:2:3", "0:4"])
def test_validate_weeks_rejects(raw):
    assert run._validate_weeks(raw)


@pytest.mark.parametrize(
    "today,week", [("2026-12-28", "52"), ("2026-02-04", "6"), ("2027-01-01", "52")]
)
def test_default_week_is_this_week(monkeypatch, today, week):
    class Today(datetime.date):
        @classmethod
        def today(cls):
            return cls.fromisoformat(today)

    monkeypatch.setattr(run.datetime, "date", Today)
    assert run._default_week() == week


def test_prefill_keeps_other_settings(monkeypatch):
    store = {"run_settings": {"noetl": True, "weeks": "16"}}
    monkeypatch.setattr(run, "user_settings", lambda: store)
    run.prefill(years=[2026], weeks="6 10")
    assert store["run_settings"] == {"noetl": True, "years": [2026], "weeks": "6 10"}


def test_overridden_problems_extracts_yes_and_soft_validation_lines():
    from gui.process import overridden_problems

    lines = [
        "Predicting first-years: 2026-10...",
        "/x/prediction_validator.py:210: UserWarning: [--yes] Historisch realisme: extreme afwijking",
        # Python print de bronregel van de warning eronder; die is geen melding.
        '  warnings.warn(f"[--yes] {msg}", UserWarning, stacklevel=2)',
        "  [PROBLEEM] Negatief aantal in telbestand week 10",
        "  [PROBLEEM] Negatief aantal in telbestand week 10",
        "Klaar.",
    ]
    assert overridden_problems(lines) == [
        "Historisch realisme: extreme afwijking",
        "Negatief aantal in telbestand week 10",
    ]


def test_overridden_problems_empty_for_clean_run():
    from gui.process import overridden_problems

    assert overridden_problems(["Predicting first-years: 2026-10...", "Klaar."]) == []
