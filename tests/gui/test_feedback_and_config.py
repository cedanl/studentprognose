"""Tests voor de feedbacklink en de instellingskiezer (#322)."""

import json
import urllib.parse

import pytest

from gui import feedback
from gui.feedback import FEEDBACK_ADDRESS, feedback_mailto
from gui.pages.config_page import _institution_choice


def test_feedback_mailto_contains_address_and_text():
    url = feedback_mailto("  Grafiek is onduidelijk & te klein  ")
    assert url.startswith(f"mailto:{FEEDBACK_ADDRESS}?")
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    assert query["body"] == ["Grafiek is onduidelijk & te klein"]
    assert query["subject"] == ["Feedback Studentprognose-GUI"]


def test_institution_choice_single_code():
    assert _institution_choice("21PK") == ["21PK"]
    assert _institution_choice(" 28DN ") == ["28DN"]


def test_institution_choice_empty():
    assert _institution_choice(None) == []
    assert _institution_choice("") == []


def test_separator_name_is_readable():
    from gui.pages.config_page import _separator_name

    assert _separator_name(",") == "komma"
    assert _separator_name(";") == "puntkomma"
    assert _separator_name("#") == "'#'"


def test_feedback_is_stored_without_user(tmp_path):
    feedback.store(str(tmp_path), {"gemak": "Makkelijk"}, "  Top!  ", "/output")
    feedback.store(str(tmp_path), {}, "x" * 9999, "/spel")
    lines = (tmp_path / feedback.FEEDBACK_FILE).read_text("utf-8").splitlines()
    first, second = map(json.loads, lines)
    assert set(first) == {"datum", "pagina", "gemak", "gebruik", "tekst"}
    assert (first["gemak"], first["gebruik"], first["tekst"]) == ("Makkelijk", None, "Top!")
    assert len(second["tekst"]) == feedback.MAX_TEXT


def test_feedback_file_cannot_grow_without_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(feedback, "MAX_FILE_BYTES", 10)
    feedback.store(str(tmp_path), {}, "eerste", "/")
    with pytest.raises(OSError):
        feedback.store(str(tmp_path), {}, "tweede", "/")


def test_feedback_text_contains_questions():
    text = feedback.as_text({"gemak": "Lastig", "gebruik": None}, " Meer uitleg ")
    assert text == "Hoe makkelijk vond je het? Lastig\nMeer uitleg"
