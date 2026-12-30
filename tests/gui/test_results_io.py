"""Tests voor gui.results_io — samenvatten van de voorspellingsoutput."""

import io
import json
import zipfile

import pandas as pd
import pytest

from gui import results_io
from studentprognose.models.cwf import CWFParams


def _sample_output():
    # Twee opleidingen × NL, voorspelling verankerd op week 10; week 11 = NaN.
    return pd.DataFrame(
        {
            "Croho groepeernaam": ["B A", "B A", "B B", "B B"],
            "Herkomst": ["NL", "NL", "NL", "NL"],
            "Examentype": ["Bachelor", "Bachelor", "Master", "Master"],
            "Collegejaar": [2024, 2024, 2024, 2024],
            "Weeknummer": [10, 11, 10, 11],
            "Prognose_cwf": [100.0, None, 50.0, None],
            "Aantal_studenten": [80.0, 80.0, 60.0, 60.0],
            "MAPE_Prognose_cwf": [0.25, None, 0.17, None],
        }
    )


def test_prediction_rows_anchors_on_prediction_week():
    rows = results_io.prediction_rows(_sample_output())
    assert len(rows) == 2  # alleen de week-10 verankerrijen
    assert set(rows["Weeknummer"]) == {10}


def test_mape_bucket_thresholds():
    assert results_io.mape_bucket(0.05) == "positive"
    assert results_io.mape_bucket(0.20) == "warning"
    assert results_io.mape_bucket(0.40) == "negative"
    assert results_io.mape_bucket(None) == "grey"


def test_programme_rows_sorted_by_deviation():
    records = results_io.programme_rows(_sample_output())
    assert len(records) == 2
    # B A: |100-80|=20 > B B: |50-60|=10 → B A eerst.
    assert records[0]["opleiding"] == "B A"
    assert records[0]["afwijking"] == 20.0
    assert records[0]["kleur"] == "negative"  # MAPE 0.25


def test_programme_rows_without_actuals_start_with_the_largest():
    records = results_io.programme_rows(_sample_output().assign(Aantal_studenten=None))
    assert [r["voorspelling"] for r in records] == [100.0, 50.0]


def test_programme_rows_include_cwf_interval_and_label():
    df = pd.DataFrame({
        "Croho groepeernaam": ["A"], "Herkomst": ["NL"], "Examentype": ["Bachelor"],
        "Collegejaar": [2024], "Weeknummer": [10], "Prognose_cwf": [90.0],
        "cwf_ondergrens": [80.0], "cwf_bovengrens": [104.0],
        "cwf_betrouwbaarheid": ["Groen"], "Aantal_studenten": [100.0],
    })
    row = results_io.programme_rows(df)[0]
    assert row["voorspelling"] == 90.0
    assert (row["ondergrens"], row["bovengrens"]) == (80.0, 104.0)
    assert row["betrouwbaarheid"] == "Groen"


def test_find_output_files_skips_empty_files(tmp_path):
    # Een leeg bestand is geen resultaat en mag de resultatenpagina niet breken (#322).
    (tmp_path / "output_first-years_cumulatief.xlsx").write_bytes(b"")
    _sample_output().to_excel(tmp_path / "output_first-years_cwf.xlsx", index=False)
    _sample_output().to_excel(tmp_path / "output_prelim_cwf.xlsx", index=False)
    (tmp_path / "output_higher-years_cwf.xlsx").write_bytes(b"")
    files = results_io.find_output_files(str(tmp_path))
    assert files == [("Eerstejaars", str(tmp_path / "output_first-years_cwf.xlsx"))]


def test_find_output_files_ignores_other_models(tmp_path):
    """De GUI kent alleen het CWF-model; uitvoer van andere modellen blijft buiten beeld."""
    for name in ("output_first-years_cumulatief.xlsx", "output_first-years_beide.xlsx"):
        _sample_output().to_excel(tmp_path / name, index=False)
    assert results_io.find_output_files(str(tmp_path)) == []


def _make_dashboards(tmp_path, *rels):
    for rel in rels:
        f = tmp_path / "visualisations" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("<html></html>")


def test_dashboard_links_only_cwf(tmp_path):
    _make_dashboards(
        tmp_path,
        "cwf/dashboard.html",
        "final/dashboard_cwf.html",
        "cumulative/dashboard.html",
    )
    assert results_io.dashboard_links(str(tmp_path)) == [
        ("Per opleiding", "cwf/dashboard.html"),
        ("Eindoverzicht", "final/dashboard_cwf.html"),
    ]


def test_dashboard_links_empty_without_dashboards(tmp_path):
    assert results_io.dashboard_links(str(tmp_path)) == []


def test_resolve_dashboard_blocks_path_traversal(tmp_path):
    _make_dashboards(tmp_path, "cwf/dashboard.html")
    (tmp_path / "secret.html").write_text("geheim")
    assert results_io.resolve_dashboard(str(tmp_path), "cwf/dashboard.html")
    assert results_io.resolve_dashboard(str(tmp_path), "../secret.html") is None
    assert results_io.resolve_dashboard(str(tmp_path), "cwf/missing.html") is None


def test_programme_rows_show_name_from_output_column():
    df = pd.DataFrame(
        {
            "Croho groepeernaam": [56604, 11111],
            "Opleidingsnaam": ["B Psychologie", None],
            "Herkomst": ["NL", "NL"],
            "Examentype": ["Bachelor", "Bachelor"],
            "Collegejaar": [2024, 2024],
            "Weeknummer": [10, 10],
            "Prognose_cwf": [100.0, 50.0],
        }
    )
    rows = {r["opleiding"]: r for r in results_io.programme_rows(df)}
    assert rows["56604"]["naam"] == "B Psychologie (56604)"
    assert rows["11111"]["naam"] == "11111"  # geen naam in de uitvoer -> code


def test_programme_rows_fall_back_to_duo_for_older_output():
    df = pd.DataFrame(
        {
            "Croho groepeernaam": [59320], "Herkomst": ["NL"], "Examentype": ["Bachelor"],
            "Collegejaar": [2024], "Weeknummer": [10], "Prognose_cwf": [10.0],
        }
    )
    assert results_io.programme_rows(df)[0]["naam"] == "B Security Studies (59320)"


def test_programme_rows_keep_legacy_names():
    rows = results_io.programme_rows(_sample_output())
    assert {r["naam"] for r in rows} == {"B A", "B B"}


def test_zip_output_dir_contains_outputs_and_dashboards(tmp_path):
    """Gehost (#350): alle uitvoer in één zip om te downloaden."""
    import io
    import zipfile

    from gui.results_io import zip_output_dir

    out = tmp_path / "data" / "output"
    (out / "visualisations" / "cwf").mkdir(parents=True)
    (out / "output_first-years_cwf.xlsx").write_bytes(b"xlsx")
    (out / "visualisations" / "cwf" / "dashboard.html").write_text("<html>")
    (tmp_path / "geheim.txt").write_text("niet meenemen")
    (out / "link").symlink_to(tmp_path / "geheim.txt")

    with zipfile.ZipFile(io.BytesIO(zip_output_dir(str(out)))) as zf:
        assert sorted(zf.namelist()) == [
            "output_first-years_cwf.xlsx",
            "visualisations/cwf/dashboard.html",
        ]
    with zipfile.ZipFile(io.BytesIO(zip_output_dir(str(tmp_path / "weg")))) as zf:
        assert zf.namelist() == []


# --- Voorspeld jaar en week, zoeken, totalen en uitleg (#355) -----------------


def _multi_moment_output():
    """Twee opleidingen × twee herkomsten, voorspeld in 2 jaren × 3 weken."""
    rows = []
    for year in (2024, 2025):
        for week in (6, 10, 45):
            for code, name in ((1, "B Aardrijkskunde"), (2, "M Biologie")):
                for origin in ("NL", "EER"):
                    rows.append(
                        {
                            "Croho groepeernaam": code,
                            "Opleidingsnaam": name,
                            "Herkomst": origin,
                            "Examentype": "Bachelor" if code == 1 else "Master",
                            "Collegejaar": year,
                            "Weeknummer": week,
                            "Prognose_cwf": 100.0 + week,
                            "cwf_ondergrens": 80.0,
                            "cwf_bovengrens": 190.0,
                            "cwf_betrouwbaarheid": "Groen" if origin == "NL" else "Rood",
                            "cwf_vulgraad": 0.95 if origin == "NL" else 0.1,
                            "Aantal_studenten": 90.0 if year == 2024 else None,
                        }
                    )
    return pd.DataFrame(rows)


def test_prediction_moments_in_academic_order():
    # Week 45 valt in het najaar en komt dus vóór week 6 van hetzelfde collegejaar.
    moments = results_io.prediction_moments(_multi_moment_output())
    assert moments == {2024: [45, 6, 10], 2025: [45, 6, 10]}


def test_prediction_moments_ignores_weeks_without_prediction():
    assert results_io.prediction_moments(_sample_output()) == {2024: [10]}
    assert results_io.prediction_moments(pd.DataFrame({"x": [1]})) == {}


def test_every_programme_appears_once_per_moment():
    df = _multi_moment_output()
    keys = ("opleiding", "herkomst", "examentype")
    everything = results_io.programme_rows(df)
    # Zonder keuze staat elke combinatie er zes keer in: de fout uit #355.
    assert len({tuple(r[k] for k in keys) for r in everything}) == len(everything) / 6

    for year, weeks in results_io.prediction_moments(df).items():
        for week in weeks:
            moment = results_io.select_moment(df, year, week)
            rows = results_io.programme_rows(moment)
            assert len(rows) == 4
            assert len({tuple(r[k] for k in keys) for r in rows}) == 4
            assert {(r["jaar"], r["week"]) for r in rows} == {(year, week)}


def test_programme_row_ids_are_unique():
    # De opleidingscode is niet uniek: dezelfde code komt per herkomst terug.
    ids = [r["id"] for r in results_io.programme_rows(_multi_moment_output())]
    assert len(set(ids)) == len(ids) == 24


def test_count_without_prediction():
    df = results_io.select_moment(_multi_moment_output(), 2024, 6)
    assert results_io.count_without_prediction(df) == 0
    df.iloc[0, df.columns.get_loc("Prognose_cwf")] = None
    assert results_io.count_without_prediction(df) == 1


def test_filter_records():
    rows = results_io.programme_rows(
        results_io.select_moment(_multi_moment_output(), 2024, 6)
    )
    count = lambda **kw: len(results_io.filter_records(rows, **kw))  # noqa: E731
    assert count() == 4
    assert count(search="BIO") == 2
    assert count(search="biologie m") == 2  # woorden in willekeurige volgorde
    assert count(search="aardrijkskunde", herkomst="NL") == 1
    assert count(examentype="Master", betrouwbaarheid="Rood") == 1
    assert count(search="bestaat niet") == 0
    assert count(search=None, herkomst=None) == 4  # leeggemaakt zoekveld


def test_totals_only_compare_complete_actuals():
    df = _multi_moment_output()
    known = results_io.programme_rows(results_io.select_moment(df, 2024, 6))
    assert results_io.totals(known) == {"voorspelling": 424.0, "werkelijk": 360.0}
    known[0]["werkelijk"] = None
    assert results_io.totals(known) == {"voorspelling": 424.0, "werkelijk": None}
    assert results_io.totals([]) == {"voorspelling": None, "werkelijk": None}


def test_format_helpers_use_dutch_notation():
    assert results_io.format_count(27836.4) == "27.836"
    assert results_io.format_count(None) == "—"
    assert results_io.format_percentage(0.1234, 1) == "12,3%"


def test_label_explanation_names_the_cause():
    params = CWFParams()

    def explain(label, fill):
        return results_io.label_explanation(
            {"betrouwbaarheid": label, "vulgraad": fill}, params
        )

    assert "te vroeg" in explain("Rood", 0.1)
    # Genoeg binnen en toch Rood: dan ligt het aan de historie, niet aan de week.
    assert "te vroeg" not in explain("Rood", 0.6)
    assert "minder dan 3 eerdere jaren" in explain("Rood", 0.6)
    assert "minstens 90% nodig" in explain("Oranje", 0.6)
    assert "niet steeds dicht genoeg" in explain("Oranje", 0.95)
    assert "steeds dichtbij" in explain("Groen", 0.95)
    # Zonder historie komt de vulgraad uit het lopende jaar: geen claim over toen.
    assert "In eerdere jaren was" not in explain("Rood", 1.0)
    assert "In eerdere jaren was" not in explain("Rood", 0.1)
    zero = {"betrouwbaarheid": "Rood", "vulgraad": 0.95, "voorspelling": 0.0}
    assert "0 studenten" in results_io.label_explanation(zero, params)
    assert explain("Rood", None)  # oudere uitvoer zonder vulgraad
    assert explain(None, 0.5) is None


def test_label_texts_follow_configured_thresholds():
    params = CWFParams(reliability_orange_min_fill=0.3, reliability_green_min_fill=0.8)
    legend = dict(results_io.label_legend(params))
    assert list(legend) == ["Groen", "Oranje", "Rood"]
    assert "80%" in legend["Groen"] and "30%" in legend["Rood"]
    row = {"betrouwbaarheid": "Rood", "vulgraad": 0.25}
    assert "minder dan 30%" in results_io.label_explanation(row, params)


def test_programme_rows_are_valid_json_with_infinite_mape():
    # Werkelijke instroom 0 geeft een oneindige MAPE; JSON kent die waarde niet.
    df = pd.DataFrame(
        [
            {
                "Croho groepeernaam": 56604,
                "Herkomst": "NL",
                "Examentype": "Bachelor",
                "Collegejaar": 2024,
                "Weeknummer": 6,
                "Prognose_cwf": 3.0,
                "Aantal_studenten": 0,
                "MAPE_Prognose_cwf": float("inf"),
            }
        ]
    )
    rows = results_io.programme_rows(df)
    assert (rows[0]["mape"], rows[0]["kleur"]) == (None, "grey")
    json.dumps(rows, allow_nan=False)


def test_zip_skips_office_lock_files(tmp_path):
    for name in ("output_a.xlsx", "~$output_a.xlsx", ".~lock.output_a.xlsx#"):
        (tmp_path / name).write_text("x")
    with zipfile.ZipFile(io.BytesIO(results_io.zip_output_dir(str(tmp_path)))) as zf:
        assert zf.namelist() == ["output_a.xlsx"]


def test_typical_margin_is_median_share_of_prediction():
    rows = [
        {"voorspelling": 100, "ondergrens": 80, "bovengrens": 120},
        {"voorspelling": 10, "ondergrens": 5, "bovengrens": 15},
        {"voorspelling": 50, "ondergrens": 45, "bovengrens": 55},
        {"voorspelling": 0, "ondergrens": None, "bovengrens": None},
    ]
    assert results_io.typical_margin(rows) == pytest.approx(0.4)


def test_typical_margin_without_intervals_is_none():
    assert results_io.typical_margin([{"voorspelling": 10}]) is None


def _known(prediction, actual, previous):
    return {"voorspelling": prediction, "werkelijk": actual, "vorig_jaar": previous}


def test_error_share_weighs_by_students_and_skips_incomplete_rows():
    rows = [_known(110, 100, 80), _known(5, 10, 10), _known(50, 40, None), _known(9, None, 9)]
    # Alleen de eerste twee zijn compleet: (10 + 5) / 110 en (20 + 0) / 110.
    assert results_io.error_share(rows) == pytest.approx(15 / 110)
    assert results_io.error_share(rows, "vorig_jaar") == pytest.approx(20 / 110)
    assert results_io.error_share([]) is None


def test_what_if_follows_the_model_formula():
    row = {"voorspelling": 100.0, "gewicht": 0.5, "ratio": 0.4, "pijplijn": 200.0}
    assert results_io.what_if(row, 0.0) == 100.0
    assert results_io.what_if(row, 0.1) == pytest.approx(104.0)
    assert results_io.what_if(row, -1.0) == pytest.approx(60.0)  # alleen eerdere jaren over
    assert results_io.what_if({**row, "gewicht": None}, 0.1) is None


def test_programme_rows_contain_last_years_intake_and_model_parts():
    df = pd.DataFrame({
        "Croho groepeernaam": [56604], "Herkomst": ["NL"], "Examentype": ["Bachelor"],
        "Collegejaar": [2024], "Weeknummer": [10], "Prognose_cwf": [90.0],
        "cwf_ratiofactor": [0.5], "cwf_gewicht": [0.8],
        "Gewogen vooraanmelders": [100.0], "Ongewogen vooraanmelders": [120.0],
        "Inschrijvingen": [10.0],
    })
    row = results_io.programme_rows(df, {(2023, "56604", "NL", "Bachelor"): 77.0})[0]
    assert row["vorig_jaar"] == 77.0
    assert (row["ratio"], row["gewicht"]) == (0.5, 0.8)
    assert (row["pijplijn"], row["aanmeldingen"]) == (110.0, 130.0)
