"""Tests voor gui.applicant_curve — aanmeldverloop in het detailvenster (#355)."""

import os

import pandas as pd
import pytest

from gui import applicant_curve

_ROW = {
    "opleiding": "56604",
    "herkomst": "NL",
    "examentype": "Bachelor",
    "jaar": 2024,
    "week": 6,
}


def _raw_rows(years=(2019, 2020, 2023, 2024, 2025), weeks=(6, 40), origin="NL"):
    return [
        {
            "Korte naam instelling": "00XX",
            "Collegejaar": year,
            "Weeknummer rapportage": week,
            "Weeknummer": week,
            "Faculteit": "Onbekend",
            "Type hoger onderwijs": "Bachelor",
            "Groepeernaam Croho": 56604,
            "Naam Croho opleiding Nederlands": 56604,
            "Croho": 56604,
            "Herinschrijving": "Nee",
            "Hogerejaars": "Nee",
            "Herkomst": origin,
            "Gewogen vooraanmelders": float(week),
            "Ongewogen vooraanmelders": week,
            "Aantal aanmelders met 1 aanmelding": 0,
            "Inschrijvingen": 0,
        }
        for year in years
        for week in weeks
    ]


def _project(tmp_path, rows):
    path = tmp_path / "data" / "input" / "vooraanmeldingen_cumulatief.csv"
    path.parent.mkdir(parents=True)
    # De lader van het pakket slaat de eerste rij onder de kop over (skiprows=[1]).
    pd.DataFrame([rows[0], *rows]).to_csv(path, sep=";", index=False)
    output = tmp_path / "data" / "output"
    output.mkdir()
    return str(output)


def test_curve_in_academic_order_with_earlier_years(tmp_path):
    output = _project(tmp_path, _raw_rows())
    curve = applicant_curve.curve_for_output(output, {}, _ROW, is_cwf=True)
    # 2025 ligt na het prognosejaar, 2019 en 2020 zijn te lang geleden.
    assert list(curve.years) == [2023, 2024]
    assert [(week, value) for _, week, value in curve.years[2024]] == [(40, 40.0), (6, 6.0)]
    assert curve.week_position == curve.years[2024][1][0]


def test_cwf_curve_includes_unknown_origin(tmp_path):
    output = _project(tmp_path, _raw_rows() + _raw_rows(origin="Onbekend"))
    cwf = applicant_curve.curve_for_output(output, {}, _ROW, is_cwf=True)
    cumulative = applicant_curve.curve_for_output(output, {}, _ROW, is_cwf=False)
    assert cwf.years[2024][1][2] == pytest.approx(6 + 6 / 3)  # een derde erbij
    assert cumulative.years[2024][1][2] == 6


@pytest.mark.parametrize("is_cwf", [True, False])
def test_curve_adds_enrolments(tmp_path, is_cwf):
    rows = [{**row, "Inschrijvingen": 5} for row in _raw_rows()]
    output = _project(tmp_path, rows)
    curve = applicant_curve.curve_for_output(output, {}, _ROW, is_cwf=is_cwf)
    assert [value for _, _, value in curve.years[2024]] == [45.0, 11.0]


def test_curve_missing_file_or_programme(tmp_path):
    output = _project(tmp_path, _raw_rows())
    other = {**_ROW, "opleiding": "99999"}
    assert applicant_curve.curve_for_output(output, {}, other, is_cwf=True) is None
    missing = {"paths": {"path_cumulative": "data/input/bestaat-niet.csv"}}
    assert applicant_curve.curve_for_output(output, missing, _ROW, is_cwf=True) is None


def test_curve_follows_changed_input(tmp_path):
    output = _project(tmp_path, _raw_rows())
    applicant_curve.curve_for_output(output, {}, _ROW, is_cwf=True)
    path = tmp_path / "data" / "input" / "vooraanmeldingen_cumulatief.csv"
    text = path.read_text().replace(";2024;", ";2022;")
    path.write_text(text)
    os.utime(path, ns=(1, 1))
    curve = applicant_curve.curve_for_output(output, {}, _ROW, is_cwf=True)
    assert 2024 not in curve.years


def test_hosted_never_reads_outside_project(tmp_path, monkeypatch):
    output = _project(tmp_path / "mijn", _raw_rows())
    _project(tmp_path / "ander", _raw_rows())
    config = {
        "paths": {"path_cumulative": "../ander/data/input/vooraanmeldingen_cumulatief.csv"}
    }
    assert applicant_curve.curve_for_output(output, config, _ROW, is_cwf=True)
    monkeypatch.setattr(applicant_curve.hosting, "is_hosted", lambda: True)
    assert applicant_curve.curve_for_output(output, config, _ROW, is_cwf=True) is None
