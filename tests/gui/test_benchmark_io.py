"""Tests voor gui.benchmark_io — de benchmark samenvatten."""

import pandas as pd
import pytest

from gui import benchmark_io


def _frame():
    return pd.DataFrame({
        "test_year": [2023, 2023, 2024],
        "Weeknummer": [14, 14, 14],
        "Aantal_studenten": [100, 50, 50],
        "Prognose_cwf": [90, 50, 60],
        "Naief_vorig_jaar": [80, 40, 50],
        "cwf_ondergrens": [85, 40, 55],
        "cwf_bovengrens": [105, 60, 70],
    })


def test_summary_compares_model_with_last_year():
    result = benchmark_io.summary(_frame())
    assert result["week"] == 14
    assert result["model"] == pytest.approx(20 / 200)
    assert result["vorig_jaar"] == pytest.approx(30 / 200)
    assert result["binnen_marge"] == pytest.approx(2 / 3)
    assert [y["jaar"] for y in result["jaren"]] == [2023, 2024]
    assert result["jaren"][1]["model"] == pytest.approx(0.2)


def test_summary_without_comparable_rows_is_none():
    assert benchmark_io.summary(_frame().assign(Naief_vorig_jaar=None)) is None
    assert benchmark_io.summary(pd.DataFrame({"a": [1]})) is None


def test_load_summary_reads_file_or_returns_none(tmp_path):
    assert benchmark_io.load_summary(None) is None
    assert benchmark_io.load_summary(str(tmp_path)) is None
    path = tmp_path / benchmark_io.FILENAME
    path.write_text("")
    assert benchmark_io.load_summary(str(tmp_path)) is None
    _frame().to_csv(path, index=False)
    assert benchmark_io.load_summary(str(tmp_path))["week"] == 14


@pytest.mark.parametrize("week,ok", [(1, True), (52, True), (0, False), (53, False), (None, False)])
def test_benchmark_week(week, ok):
    from gui.pages.benchmark import _valid_week

    assert _valid_week(week) is ok
