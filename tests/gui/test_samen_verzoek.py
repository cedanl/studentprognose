"""Tests voor gui.samen_verzoek: wie ziet wat, en wanneer."""

import pytest

from gui import samen_data as data
from gui import samen_verzoek as verzoek


@pytest.fixture
def programme():
    found = data.programme_by_name("Commerciële Economie")
    assert found is not None
    return found


@pytest.fixture
def request_(programme):
    return verzoek.Request(
        programme.name, "Hoe houden jullie ze vast?", verzoek.partners(programme)[0]
    )


def test_figures_stay_hidden_until_the_other_agrees(request_, programme):
    assert request_.visible_figures(programme) is None
    assert request_.send()
    assert request_.visible_figures(programme) is None
    assert request_.accept(set(verzoek.ITEMS))
    assert request_.visible_figures(programme) is not None


@pytest.mark.parametrize("end", ["decline", "stop"])
def test_figures_are_hidden_after_no_or_stop(request_, programme, end):
    request_.send()
    if end == "stop":
        request_.accept(set(verzoek.ITEMS))
    assert getattr(request_, end)()
    assert request_.visible_figures(programme) is None
    assert not request_.is_running


def test_sharing_less_counts_for_both_sides(request_):
    request_.items = {verzoek.APPLICANTS, verzoek.INTAKE}
    request_.send()
    assert request_.accept({verzoek.APPLICANTS, verzoek.STORY})
    # Minder mag; iets toevoegen waar niet om gevraagd is niet.
    assert request_.items == {verzoek.APPLICANTS}
    assert request_.trimmed == {verzoek.INTAKE}


def test_agreeing_to_nothing_is_not_an_agreement(request_):
    request_.send()
    assert not request_.accept(set())
    assert request_.status == verzoek.SENT


def test_steps_only_work_in_order(request_):
    assert not request_.accept(set(verzoek.ITEMS))
    assert not request_.decline()
    assert not request_.plan(verzoek.SLOTS[0])
    assert not request_.stop()
    assert request_.send()
    assert not request_.send()
    assert request_.withdraw()
    assert request_.status == verzoek.DRAFT


def test_planning_keeps_the_figures_open(request_, programme):
    request_.send()
    request_.accept(set(verzoek.ITEMS))
    assert not request_.plan("ooit")
    assert request_.plan(verzoek.SLOTS[1])
    assert request_.visible_figures(programme) is not None
    assert request_.stop()


def test_incomplete_request_explains_what_is_missing(request_):
    request_.question = "   "
    assert "vraag" in request_.problem
    request_.items = set()
    assert "onderdeel" in request_.problem
    request_.partner = None
    assert "hogeschool" in request_.problem
    assert not request_.send()


def test_long_question_is_cut_off(request_):
    request_.question = "x" * 500
    request_.send()
    assert len(request_.question) == verzoek.MAX_QUESTION


@pytest.mark.parametrize("p", data.programmes(), ids=lambda p: p.name)
def test_partner_figures_match_the_group_figure(p):
    """Eén-op-één zie je dezelfde groei als waarmee de ander in de groep meetelt."""
    found = verzoek.partners(p)
    assert found and verzoek.hidden_partners(p) >= 1
    for i, partner in enumerate(found):
        figures = verzoek.partner_figures(p, partner)
        assert abs(figures.growth - p.peers_forecast[i]) <= 1
        assert abs(figures.applicant_growth - p.peers_applicants[i]) <= 1
        assert max(abs(figures.growth), abs(figures.applicant_growth)) <= 20


def test_example_shows_a_difference_after_applying(programme):
    mine = verzoek.own_figures(programme)
    theirs = verzoek.partner_figures(programme, verzoek.partners(programme)[0])
    both = {verzoek.APPLICANTS, verzoek.INTAKE}
    assert verzoek.conclusion(mine, theirs, both) == "Het verschil ontstaat ná het aanmelden"


def test_conclusion_only_uses_what_is_shared(programme):
    mine = verzoek.own_figures(programme)
    theirs = verzoek.partner_figures(programme, verzoek.partners(programme)[0])
    assert "aanmeld" not in verzoek.conclusion(mine, theirs, {verzoek.INTAKE}).lower()
    assert "instroom" not in verzoek.conclusion(mine, theirs, {verzoek.APPLICANTS}).lower()
    assert "geen cijfers" in verzoek.conclusion(mine, theirs, {verzoek.STORY})
    assert verzoek.summary(mine, theirs, {verzoek.STORY}) == []


def test_bijna_gelijke_cijfers_staan_boven_elkaar():
    """Anders verdwijnt de ruit van de ander achter de stip."""
    from gui.components.samen import duo_html

    near, far = duo_html(1, 0), duo_html(-14, 6)
    assert "top:5px" in near and "top:25px" in near
    assert "top:5px" not in far and "top:25px" not in far
