"""Tests voor het jarenoverzicht op Uitvoeren."""

from gui.components.train_test_viz import render, year_roles


def test_years_before_forecast_are_learned_from():
    assert year_roles([2024], 2021, 2025, []) == [
        (2021, "leert"),
        (2022, "leert"),
        (2023, "leert"),
        (2024, "voorspelt"),
    ]


def test_learning_stops_at_last_year_with_known_intake():
    assert year_roles([2026], 2023, 2024, []) == [
        (2023, "leert"),
        (2024, "leert"),
        (2026, "voorspelt"),
    ]


def test_excluded_year_is_marked_but_forecast_year_is_protected():
    roles = dict(year_roles([2024], 2021, 2025, [2022, 2024]))
    assert roles[2022] == "uitgesloten"
    assert roles[2024] == "voorspelt"


def test_multiple_forecast_years():
    assert dict(year_roles([2023, 2025], 2022, 2025, [])) == {
        2022: "leert",
        2023: "voorspelt",
        2024: "leert",
        2025: "voorspelt",
    }


def test_without_year_there_is_a_hint_instead_of_cells():
    assert year_roles([], 2021, 2025, []) == []
    assert "Kies een prognosejaar" in render([], 2021, 2025, [])


def test_every_cell_says_in_words_what_it_means():
    html = render([2024], 2022, 2025, [2022])
    for text in ("Model leert hiervan", "Telt niet mee", "Dit voorspel je"):
        assert text in html
