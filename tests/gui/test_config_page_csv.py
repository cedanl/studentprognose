"""Tests voor het defensief inlezen van telbestand-CSV's op de configuratiepagina.

Telbestanden komen zowel puntkomma-gescheiden (legacy Studielink) als
komma-gescheiden (SQL-export, o.a. de demodataset) voor. De
opleiding-dropdowns moeten beide formaten kunnen lezen, anders blijven ze leeg.

Slaat over als NiceGUI niet geïnstalleerd is (de `gui`-extra is optioneel).
"""

import pytest

pytest.importorskip("nicegui", reason="gui-extra niet geïnstalleerd")

import pandas as pd

from gui.pages.config_page import _ConfigView, _load_brincodes


def _write_csv(path, sep):
    pd.DataFrame(
        {"Isatcode": [30008, 56604], "Groepeernaam": ["B Psychologie", "B Geneeskunde"]}
    ).to_csv(path, sep=sep, index=False)


def test_detect_csv_sep_semicolon(tmp_path):
    path = tmp_path / "semi.csv"
    _write_csv(path, ";")
    assert _ConfigView._detect_csv_sep(str(path)) == ";"


def test_detect_csv_sep_comma(tmp_path):
    path = tmp_path / "comma.csv"
    _write_csv(path, ",")
    assert _ConfigView._detect_csv_sep(str(path)) == ","


def test_detect_csv_sep_missing_file_falls_back_to_semicolon(tmp_path):
    assert _ConfigView._detect_csv_sep(str(tmp_path / "nope.csv")) == ";"


@pytest.mark.parametrize("sep", [";", ","])
def test_read_table_autodetects_separator(tmp_path, sep):
    path = tmp_path / "tel.csv"
    _write_csv(path, sep)
    # Zonder expliciete sep moet elk formaat correct in >1 kolom worden gelezen.
    df = _ConfigView._read_table(str(path))
    assert df is not None
    assert list(df.columns) == ["Isatcode", "Groepeernaam"]


@pytest.mark.parametrize("sep", [";", ","])
def test_read_table_honours_explicit_separator(tmp_path, sep):
    path = tmp_path / "tel.csv"
    _write_csv(path, sep)
    df = _ConfigView._read_table(str(path), sep=_ConfigView._detect_csv_sep(str(path)))
    assert df is not None
    assert list(df.columns) == ["Isatcode", "Groepeernaam"]


def test_read_table_missing_returns_none(tmp_path):
    assert _ConfigView._read_table(str(tmp_path / "nope.csv")) is None


def test_read_table_reads_only_requested_columns(tmp_path):
    path = tmp_path / "tel.csv"
    path.write_text("Isatcode,Brincode,Aantal\n56604,21PK,30\n", encoding="utf-8")
    df = _ConfigView._read_table(
        str(path), sep=",", columns=("Isatcode", "Groepeernaam")
    )
    assert list(df.columns) == ["Isatcode"]
    assert df["Isatcode"].tolist() == [56604]


def test_load_brincodes_is_unique_sorted_and_skips_unusable_files(tmp_path):
    tel_dir = tmp_path / "data" / "input_raw" / "telbestanden"
    tel_dir.mkdir(parents=True)
    (tel_dir / "a.csv").write_text("Brincode,Aantal\n21PK,1\n 21PB ,2\n21PK,3\n,4\n")
    (tel_dir / "zonder_kolom.csv").write_text("Isatcode,Aantal\n56604,1\n")
    (tel_dir / "leeg.csv").write_text("")
    assert _load_brincodes(str(tmp_path)) == ["21PB", "21PK"]
    assert _load_brincodes(str(tmp_path / "bestaat_niet")) == []


def test_config_view_loads_without_ui_context(tmp_path):
    # De pagina laadt de gegevens in een aparte thread; daar is geen UI-context.
    view = _ConfigView(str(tmp_path / "ontbreekt.json"))
    assert view._load_error is not None
