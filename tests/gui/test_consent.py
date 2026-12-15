"""Tests voor de toestemmingslogica van foutmeldingen in de GUI (#336)."""

import json

import pytest

from gui.components import consent
from studentprognose.error_reporting import read_consent


def _config(tmp_path, value):
    path = tmp_path / "configuration.json"
    path.write_text(json.dumps({"error_reporting": {"consent": value}}), encoding="utf-8")
    return str(path)


# ─── Vraag bij de start ────────────────────────────────────────────────────


def test_asks_at_start_when_gui_has_no_choice():
    # Geen project nodig: de vraag komt op de eerste pagina.
    assert consent.should_ask({}) is True


@pytest.mark.parametrize("value", [True, False])
def test_does_not_ask_once_chosen(value):
    assert consent.should_ask({consent.STORAGE_KEY: value}) is False


@pytest.mark.parametrize("value", [None, "ja", 1])
def test_non_bool_storage_counts_as_no_choice(value):
    assert consent.gui_choice({consent.STORAGE_KEY: value}) is None


# ─── Keuze overnemen in projecten ──────────────────────────────────────────


@pytest.mark.parametrize("choice", [True, False])
def test_sync_writes_choice_to_project_without_choice(tmp_path, choice):
    path = _config(tmp_path, None)
    assert consent.sync_project_consent(path, choice) is True
    assert read_consent(path) is choice


@pytest.mark.parametrize("existing", [True, False])
def test_sync_keeps_existing_project_choice(tmp_path, existing):
    # Bijv. via `studentprognose --foutmeldingen` gezet: niet overschrijven.
    path = _config(tmp_path, existing)
    assert consent.sync_project_consent(path, not existing) is False
    assert read_consent(path) is existing


def test_sync_without_gui_choice_changes_nothing(tmp_path):
    path = _config(tmp_path, None)
    assert consent.sync_project_consent(path, None) is False
    assert read_consent(path) is None


def test_sync_without_project_is_noop(tmp_path):
    assert consent.sync_project_consent(None, True) is False
    assert consent.sync_project_consent(str(tmp_path / "x.json"), True) is False


def test_explanation_lists_what_is_not_sent():
    joined = " ".join(consent.NOT_SENT)
    for word in ("data", "persoonsgegevens", "bestandspaden", "pakketten"):
        assert word in joined
