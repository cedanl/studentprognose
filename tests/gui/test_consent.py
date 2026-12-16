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


def test_asks_without_choice():
    assert consent.should_ask_in_tab({}, {}) is True


@pytest.mark.parametrize("choice", [True, False])
def test_does_not_ask_again_after_choice(choice):
    # Ook na "nee" niet opnieuw vragen, ook niet in een nieuw tabblad:
    # wijzigen kan met de schakelaar.
    assert consent.should_ask_in_tab({consent.STORAGE_KEY: choice}, {}) is False


def test_asks_only_once_per_tab():
    tab = {}
    consent.mark_asked_in_tab(tab)
    assert consent.should_ask_in_tab({}, tab) is False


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


# ─── Schakelaar in de zijbalk ──────────────────────────────────────────────


def test_toggle_shows_project_choice_first(tmp_path):
    path = _config(tmp_path, False)
    assert consent.current_choice(path, {consent.STORAGE_KEY: True}) is False


def test_toggle_falls_back_to_gui_choice(tmp_path):
    path = _config(tmp_path, None)
    assert consent.current_choice(path, {consent.STORAGE_KEY: True}) is True
    assert consent.current_choice(None, {consent.STORAGE_KEY: True}) is True


def test_toggle_without_any_choice_is_off():
    assert consent.current_choice(None, {}) is False


@pytest.mark.parametrize("choice", [True, False])
def test_toggle_overwrites_project_choice(tmp_path, monkeypatch, choice):
    stored = {}
    monkeypatch.setattr(consent, "remember_choice", lambda c: stored.update(v=c))
    path = _config(tmp_path, not choice)
    assert consent.set_choice(path, choice) is True
    assert read_consent(path) is choice
    assert stored == {"v": choice}


def test_toggle_without_project_only_remembers(monkeypatch):
    stored = {}
    monkeypatch.setattr(consent, "remember_choice", lambda c: stored.update(v=c))
    assert consent.set_choice(None, True) is False
    assert stored == {"v": True}
