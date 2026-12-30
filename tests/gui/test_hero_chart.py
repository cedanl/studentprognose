"""Tests voor de interactieve voorbeeldgrafiek op de startpagina."""

from gui.components import hero_chart


def test_runs_from_october_to_september_with_shrinking_margin():
    names = [name for name, _, _ in hero_chart.MONTHS]
    halves = [half for _, _, half in hero_chart.MONTHS]
    assert (names[0], names[-1], len(names)) == ("oktober", "september", 12)
    assert halves == sorted(halves, reverse=True) and halves[-1] == 0


def test_opens_on_february_and_says_numbers_are_made_up():
    assert hero_chart.readout(hero_chart.START) == {
        "month": "februari",
        "value": "412",
        "note": "studenten verwacht, marge 320–504",
    }
    assert "verzonnen cijfers" in hero_chart._html()


def test_last_month_is_the_actual_intake():
    assert "werkelijke instroom" in hero_chart.readout(11)["note"]
