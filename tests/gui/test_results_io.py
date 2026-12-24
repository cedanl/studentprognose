"""Tests voor gui.results_io — samenvatten van de voorspellingsoutput."""

import io
import zipfile

import pandas as pd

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
            "SARIMA_cumulative": [100.0, None, 50.0, None],
            "Aantal_studenten": [80.0, 80.0, 60.0, 60.0],
            "Prognose_ratio": [90.0, 88.0, 55.0, 54.0],
            "MAPE_SARIMA_cumulative": [0.25, None, 0.17, None],
            "MAPE_Prognose_ratio": [0.12, None, 0.08, None],
            "MAE_SARIMA_cumulative": [20.0, None, 10.0, None],
            "MAE_Prognose_ratio": [10.0, None, 5.0, None],
        }
    )


def test_prediction_rows_anchors_on_prediction_week():
    rows = results_io.prediction_rows(_sample_output())
    assert len(rows) == 2  # alleen de week-10 verankerrijen
    assert set(rows["Weeknummer"]) == {10}


def test_compute_kpis():
    kpis = results_io.compute_kpis(_sample_output())
    assert kpis["n_programmes"] == 2
    assert kpis["year"] == 2024
    assert kpis["week"] == 10
    # Prognose_ratio heeft de laagste gemiddelde MAPE ((0.12+0.08)/2=0.10).
    assert kpis["best_model"] == "Prognose_ratio"
    assert abs(kpis["best_mape"] - 0.10) < 1e-9


def test_model_comparison():
    rows = results_io.prediction_rows(_sample_output())
    comp = results_io.model_comparison(rows)
    assert comp["SARIMA_cumulative"] == 15.0  # (20+10)/2
    assert comp["Prognose_ratio"] == 7.5  # (10+5)/2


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


def test_audit_diff_needs_two_runs():
    single = _sample_output().assign(Run_date="2024-01-01")
    assert results_io.audit_diff(single)["available"] is False


def test_audit_diff_detects_new_and_shifts():
    run1 = pd.DataFrame(
        {
            "Croho groepeernaam": ["B A"],
            "Herkomst": ["NL"],
            "Examentype": ["Bachelor"],
            "Weeknummer": [10],
            "SARIMA_cumulative": [100.0],
            "Run_date": ["2024-01-01"],
        }
    )
    run2 = pd.DataFrame(
        {
            "Croho groepeernaam": ["B A", "B NEW"],
            "Herkomst": ["NL", "NL"],
            "Examentype": ["Bachelor", "Master"],
            "Weeknummer": [10, 10],
            "SARIMA_cumulative": [130.0, 40.0],  # B A +30%
            "Run_date": ["2024-01-08", "2024-01-08"],
        }
    )
    diff = results_io.audit_diff(pd.concat([run1, run2], ignore_index=True))
    assert diff["available"] is True
    assert any("B NEW" in p for p in diff["new_programmes"])
    assert diff["shifts"] and abs(diff["shifts"][0]["verschil"] - 0.30) < 1e-9


def test_programme_rows_include_cwf_interval_and_label():
    df = pd.DataFrame({
        "Croho groepeernaam": ["A"], "Herkomst": ["NL"], "Examentype": ["Bachelor"],
        "Collegejaar": [2024], "Weeknummer": [10], "Prognose_cwf": [90.0],
        "cwf_ondergrens": [80.0], "cwf_bovengrens": [104.0],
        "cwf_betrouwbaarheid": ["Groen"], "Aantal_studenten": [100.0],
    })
    assert results_io.primary_prediction_column(df) == "Prognose_cwf"
    row = results_io.programme_rows(df)[0]
    assert row["voorspelling"] == 90.0
    assert (row["ondergrens"], row["bovengrens"]) == (80.0, 104.0)
    assert row["betrouwbaarheid"] == "Groen"


def test_find_output_files_skips_empty_files(tmp_path):
    # Een leeg bestand is geen resultaat en mag de resultatenpagina niet breken (#322).
    (tmp_path / "output_first-years_cumulatief.xlsx").write_bytes(b"")
    _sample_output().to_excel(tmp_path / "output_first-years_cwf.xlsx", index=False)
    names = [name for name, _ in results_io.find_output_files(str(tmp_path))]
    assert names == ["output_first-years_cwf.xlsx"]


def _make_dashboards(tmp_path, *rels):
    for rel in rels:
        f = tmp_path / "visualisations" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("<html></html>")


def test_dashboard_links_per_mode(tmp_path):
    _make_dashboards(
        tmp_path,
        "cwf/dashboard.html",
        "final/dashboard_cwf.html",
        "cumulative/dashboard.html",
    )
    assert results_io.dashboard_links(str(tmp_path), "output_first-years_cwf.xlsx") == [
        ("CWF", "cwf/dashboard.html"),
        ("Eindoverzicht", "final/dashboard_cwf.html"),
    ]
    # Cumulatief heeft hier geen eigen eindoverzicht: alleen de modelpagina.
    assert results_io.dashboard_links(
        str(tmp_path), "output_first-years_cumulatief.xlsx"
    ) == [("Cumulatief", "cumulative/dashboard.html")]


def test_dashboard_links_empty_without_dashboards(tmp_path):
    assert (
        results_io.dashboard_links(str(tmp_path), "output_first-years_cwf.xlsx") == []
    )


def test_resolve_dashboard_blocks_path_traversal(tmp_path):
    _make_dashboards(tmp_path, "cwf/dashboard.html")
    (tmp_path / "secret.html").write_text("geheim")
    assert results_io.resolve_dashboard(str(tmp_path), "cwf/dashboard.html")
    assert results_io.resolve_dashboard(str(tmp_path), "../secret.html") is None
    assert results_io.resolve_dashboard(str(tmp_path), "cwf/missing.html") is None


def test_model_label_readable_names():
    assert results_io.model_label("Prognose_ratio") == "Ratio-model"
    assert results_io.model_label("SARIMA_cumulative") == "Cumulatief (SARIMA)"
    assert results_io.model_label("Onbekend_model") == "Onbekend_model"
    assert results_io.model_label(None) == ""


def test_programme_rows_show_name_from_output_column():
    df = pd.DataFrame(
        {
            "Croho groepeernaam": [56604, 11111],
            "Opleidingsnaam": ["B Psychologie", None],
            "Herkomst": ["NL", "NL"],
            "Examentype": ["Bachelor", "Bachelor"],
            "Collegejaar": [2024, 2024],
            "Weeknummer": [10, 10],
            "SARIMA_cumulative": [100.0, 50.0],
        }
    )
    rows = {r["opleiding"]: r for r in results_io.programme_rows(df)}
    assert rows["56604"]["naam"] == "B Psychologie (56604)"
    assert rows["11111"]["naam"] == "11111"  # geen naam in de uitvoer -> code


def test_programme_rows_fall_back_to_duo_for_older_output():
    df = pd.DataFrame(
        {
            "Croho groepeernaam": [59320], "Herkomst": ["NL"], "Examentype": ["Bachelor"],
            "Collegejaar": [2024], "Weeknummer": [10], "SARIMA_cumulative": [10.0],
        }
    )
    assert results_io.programme_rows(df)[0]["naam"] == "B Security Studies (59320)"


def test_programme_rows_keep_legacy_names():
    rows = results_io.programme_rows(_sample_output())
    assert {r["naam"] for r in rows} == {"B A", "B B"}


def test_audit_diff_labels_programmes_with_names():
    base = {"Herkomst": ["NL"], "Examentype": ["Bachelor"], "Weeknummer": [10]}
    run1 = pd.DataFrame({**base, "Croho groepeernaam": [59320], "SARIMA_cumulative": [100.0],
                         "Run_date": ["2024-01-01"]})
    run2 = pd.DataFrame({**base, "Croho groepeernaam": [59320], "SARIMA_cumulative": [150.0],
                         "Run_date": ["2024-01-08"]})
    diff = results_io.audit_diff(pd.concat([run1, run2], ignore_index=True))
    assert diff["shifts"][0]["opleiding"].startswith("B Security Studies (59320)")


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
            kpis = results_io.compute_kpis(moment)
            assert (kpis["year"], kpis["week"]) == (year, week)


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
    assert explain("Rood", None)  # oudere uitvoer zonder vulgraad
    assert explain(None, 0.5) is None


def test_label_texts_follow_configured_thresholds():
    params = CWFParams(reliability_orange_min_fill=0.3, reliability_green_min_fill=0.8)
    legend = dict(results_io.label_legend(params))
    assert list(legend) == ["Groen", "Oranje", "Rood"]
    assert "80%" in legend["Groen"] and "30%" in legend["Rood"]
    row = {"betrouwbaarheid": "Rood", "vulgraad": 0.25}
    assert "minder dan 30%" in results_io.label_explanation(row, params)


def test_zip_skips_office_lock_files(tmp_path):
    for name in ("output_a.xlsx", "~$output_a.xlsx", ".~lock.output_a.xlsx#"):
        (tmp_path / name).write_text("x")
    with zipfile.ZipFile(io.BytesIO(results_io.zip_output_dir(str(tmp_path)))) as zf:
        assert zf.namelist() == ["output_a.xlsx"]
