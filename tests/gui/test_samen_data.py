"""Tests voor gui.samen_data: de fictieve cijfers en de duiding ervan."""

import pytest

from gui import samen_data as data


def test_band_is_hidden_below_minimum_group():
    values = tuple(range(data.MIN_GROUP))
    assert data.group_band(values[:-1]) is None
    assert data.group_band(values) is not None


def test_small_group_never_reveals_group_figures():
    small = [p for p in data.programmes() if p.n_peers < data.MIN_GROUP]
    assert small, "het voorbeeld moet de privacyregel laten zien"
    for p in small:
        assert data.mirror_position(p) == data.HIDDEN
        assert data.group_band(p.peers_applicants) is None


def test_example_shows_every_situation():
    assert {data.mirror_position(p) for p in data.programmes()} == {
        data.IN_LINE,
        data.ABOVE,
        data.BELOW,
        data.HIDDEN,
    }
    readings = " ".join(data.mirror_reading(p) for p in data.programmes())
    assert "vóór het aanmelden" in readings and "ná het aanmelden" in readings


def test_question_matches_the_cause():
    below = [p for p in data.programmes() if data.mirror_position(p) == data.BELOW]
    causes = {data.differs_before_applying(p) for p in below}
    assert causes == {True, False}
    assert len({data.mirror_question(p) for p in below}) == 2


def test_small_difference_is_in_line():
    for p in data.programmes():
        band = data.group_band(p.peers_forecast)
        if band and abs(p.growth - band.mid) <= data.IN_LINE_MARGIN:
            assert data.mirror_position(p) == data.IN_LINE


def test_figures_are_stable_between_starts():
    data.programmes.cache_clear()
    first = data.programmes()
    data.programmes.cache_clear()
    assert data.programmes() == first


def test_own_sector_totals_match_the_programmes():
    assert {p.sector for p in data.programmes()} == set(data.SECTORS)
    assert sum(data.own_sector_series(s)[-1] for s in data.SECTORS) == sum(
        p.forecast for p in data.programmes()
    )


@pytest.mark.parametrize("scope", ["all", data.HBO, data.WO])
def test_overall_is_the_sum_of_sectors(scope):
    views = data.sector_views(scope)
    assert data.overall(scope).total[-1] == sum(v.total[-1] for v in views)
    assert data.participant_count(scope) >= data.MIN_GROUP


def test_university_view_excludes_own_institution():
    view = data.overall(data.WO)
    assert view.own is None
    assert data.national_position(view) == data.HIDDEN
    assert "universiteiten" in data.board_sentence(view, data.WO)


def test_headline_matches_the_position():
    total = data.overall()
    assert data.national_position(total) == data.IN_LINE
    assert "volgt" in data.national_headline(total)
    assert "minder studenten" in data.national_headline(data.overall(data.WO))


def test_board_sentence_names_the_chosen_group():
    view = data.sector_views(data.HBO)[0]
    assert "deelnemende hogescholen" in data.board_sentence(view, data.HBO)


def test_all_growth_fits_the_axis():
    pytest.importorskip("nicegui", reason="gui-extra niet geïnstalleerd")
    from gui.components.samen import AXIS_MAX

    values = []
    for p in data.programmes():
        band = data.group_band(p.peers_forecast)
        values += [p.growth, *((band.low, band.high) if band else ())]
    for scope in ("all", data.HBO, data.WO):
        for v in data.sector_views(scope):
            values += [v.growth, v.own_growth or 0]
    assert max(map(abs, values)) <= AXIS_MAX


@pytest.mark.parametrize(("value", "text"), [(3, "+3%"), (-12, "−12%"), (0, "0%")])
def test_fmt_pct(value, text):
    assert data.fmt_pct(value) == text
