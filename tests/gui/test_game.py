"""Tests voor het spel *Versla het model* en de bewijskaart (pure logica)."""

import random

import pytest

from gui import game
from gui.components import evidence
from gui.pages.methodology import example


def _row(i, prediction=100.0, actual=90.0, **extra):
    return {
        "id": str(i), "voorspelling": prediction, "werkelijk": actual,
        "vorig_jaar": 80.0, "aanmeldingen": 200.0, **extra,
    }


def test_playable_needs_complete_rows_of_some_size():
    rows = [_row(1), _row(2, actual=None), _row(3, vorig_jaar=None), _row(4, actual=3.0)]
    assert [r["id"] for r in game.playable(rows)] == ["1"]


def test_draw_prefers_programmes_not_seen_before():
    rows = [_row(i) for i in range(12)]
    first = game.draw(rows, set(), random.Random(1))
    used = {r["id"] for r in first}
    second = game.draw(rows, used, random.Random(1))
    assert len(first) == len(second) == game.ROUND_SIZE
    assert not used & {r["id"] for r in second}
    assert len(game.draw(rows, {r["id"] for r in rows}, random.Random(1))) == game.ROUND_SIZE
    assert len(game.draw(rows[:2], set(), random.Random(1))) == 2


def test_score_and_winner():
    rows = [_row(1), _row(2), _row(3)]  # het model zit er steeds 10 naast
    result = game.score([95, 60, 80], rows)
    assert result == {"jij": 1, "model": 1, "jij_ernaast": 45.0, "model_ernaast": 30.0}
    assert game.closing_line(result) == "Gelijkspel"
    assert game.closing_line({"jij": 3, "model": 2}).startswith("Jij hebt")
    assert game.closing_line({"jij": 1, "model": 4}).startswith("Het model wint")


def test_starting_week_is_closest_to_preferred():
    assert game.starting_week([2, 4, 6, 22]) == 6
    assert game.starting_week([20, 22]) == 20


@pytest.mark.parametrize(
    "model,naive,start",
    [(0.10, 0.20, "Het model zat dichterbij"), (0.20, 0.10, "Vorig jaar aanhouden was"),
     (0.100, 0.103, "Het model zat er even ver")],
)
def test_verdict_is_honest_in_both_directions(model, naive, start):
    assert evidence.verdict(model, naive).startswith(start)


def test_evidence_bars_scale_to_the_largest():
    html = evidence.bars_html(0.1, 0.2)
    assert "width:50.0%" in html and "width:100.0%" in html and "10,0% ernaast" in html
    assert "width:0.0%" in evidence.bars_html(0, 0)


def test_methodology_example_moves_from_history_to_applicants():
    assert (example(0), example(1)) == (380, 460)
    assert example(0.5) == 420
