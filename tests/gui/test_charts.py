"""Tests voor de grafiekopties op Resultaten (pure functies)."""

import json

import pytest

from gui import theme
from gui.applicant_curve import ApplicantCurve
from gui.components import charts


def _row(name="A", **extra):
    return {
        "naam": name, "herkomst": "NL", "examentype": "Master", "voorspelling": 100.0,
        "werkelijk": 90.0, "ondergrens": 80.0, "bovengrens": 130.0,
        "betrouwbaarheid": "Oranje", **extra,
    }


def test_programmes_margin_runs_from_lower_to_upper_in_label_color():
    base, margin, actual, forecast = charts.programmes([_row()], 200)["series"]
    assert base["data"] == [80.0]
    assert margin["data"][0]["value"] == 50.0
    assert margin["data"][0]["itemStyle"]["color"] == theme.LABEL_COLORS["Oranje"]
    assert actual["data"][0]["value"] == [90.0, 0]
    assert forecast["data"][0]["value"] == [100.0, 0]


def test_programmes_without_actual_or_interval_keeps_series_count():
    # Een gelijk aantal reeksen is nodig om de overgang tussen weken te animeren.
    bare = _row(werkelijk=None, ondergrens=None, bovengrens=None, betrouwbaarheid=None)
    options = charts.programmes([_row(), bare])
    assert len(options["series"]) == len(charts.programmes([])["series"])
    assert len(options["series"][2]["data"]) == 1
    assert options["series"][1]["data"][1]["value"] == 0


def test_tooltips_escape_programme_names():
    assert "esc(r.naam)" in charts.programmes([_row()])["tooltip"][":formatter"]


def test_season_marks_current_week_and_total_has_no_band():
    points = [{"voorspelling": 3549, "werkelijk": 3068}, {"voorspelling": 3085, "werkelijk": 3068}]
    series = charts.season([2, 22], points, 1)["series"]
    assert series[1]["data"] == [None, None]  # intervallen zijn niet optelbaar
    assert series[2]["data"] == [3068, 3068]
    assert series[-1]["data"] == [[1, 3085]]


@pytest.mark.parametrize("low,high", [(0, 0), (3, 7), (3068, 3549), (245, 420), (0, 120000)])
def test_nice_range_contains_values_in_round_steps(low, high):
    bottom, top = charts._nice_range(low, high)
    assert 0 <= bottom <= low and high <= top
    assert (top - bottom) % 4 == 0


def test_applicants_aligns_years_on_the_same_weeks():
    curve = ApplicantCurve({2023: [(1, 40, 5.0), (2, 41, 8.0)], 2024: [(2, 41, 9.0)]}, 3)
    options = charts.applicants(curve, 2024, 42)
    assert options["xAxis"]["data"] == ["40", "41", "42"]
    assert options["series"][0]["data"] == [5.0, 8.0, None]
    assert options["series"][1]["data"] == [None, 9.0, None]
    assert options["series"][1]["lineStyle"]["color"] == theme.NPULS_BLUE


def test_options_are_json_serialisable():
    json.dumps(charts.programmes([_row()]), allow_nan=False)
    json.dumps(charts.season([1], [_row()], 0), allow_nan=False)
    json.dumps(charts.evidence([6, 10], [0.2, 0.1], [0.3, 0.3]), allow_nan=False)


def test_sector_trend_keeps_series_count_and_dots_only_the_forecast():
    years = [2024, 2025, 2026, 2027]
    group, own = [100, 98, 97, 90], [100, 99, 95, 85]
    both = charts.sector_trend(years, group, own, "Hogescholen")
    alone = charts.sector_trend(years, group, None, "Universiteiten")
    assert len(both["series"]) == len(alone["series"]) == 4
    solid, dotted = both["series"][2:]
    assert solid["data"] == [100, 99, 95]
    assert dotted["data"] == [None, None, {"value": 95, "symbolSize": 0}, 85]
    assert dotted["lineStyle"]["type"] == "dotted"
    assert dotted["lineStyle"]["color"] == theme.NPULS_BLUE
    assert alone["legend"]["data"] == ["Universiteiten"]
    assert both["yAxis"]["min"] < 85 and both["yAxis"]["max"] > 100
    json.dumps(both)
