"""Tests voor de toestemmingslogica van foutmeldingen in de GUI (#336)."""

import json

import pytest

from gui.components import consent


@pytest.fixture(autouse=True)
def _reset_session():
    consent._ASKED_THIS_SESSION.clear()
    yield
    consent._ASKED_THIS_SESSION.clear()


def _config(tmp_path, value):
    path = tmp_path / "configuration.json"
    path.write_text(json.dumps({"error_reporting": {"consent": value}}), encoding="utf-8")
    return str(path)


def test_asks_for_project_without_choice(tmp_path):
    assert consent.should_ask("/run", _config(tmp_path, None)) is True


@pytest.mark.parametrize("value", [True, False])
def test_does_not_ask_when_chosen(tmp_path, value):
    assert consent.should_ask("/run", _config(tmp_path, value)) is False


def test_does_not_ask_without_project():
    assert consent.should_ask("/", None) is False


def test_does_not_ask_on_config_page(tmp_path):
    # Daar staat de schakelaar; de pagina bewaart de config zelf.
    assert consent.should_ask("/config", _config(tmp_path, None)) is False


def test_asks_once_per_session(tmp_path):
    path = _config(tmp_path, None)
    consent._ASKED_THIS_SESSION.add(path)
    assert consent.should_ask("/run", path) is False


def test_explanation_lists_what_is_not_sent():
    joined = " ".join(consent.NOT_SENT)
    for word in ("data", "persoonsgegevens", "bestandspaden", "pakketten"):
        assert word in joined
