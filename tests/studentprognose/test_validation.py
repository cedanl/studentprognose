import os
import re
import sys
from unittest.mock import patch

import pandas as pd
import pytest

from studentprognose.data.validation import (
    ValidationResult,
    _check_categoricals_per_programme,
    _check_file_presence,
    _check_nan_rate,
    _check_telbestand_completeness,
    _coerce_to_numeric,
    _handle_result,
    _normalize_series,
    _print_file_overview,
    _check_oktober_requirement,
    _required_files_for,
    _resolve_column,
    _validate_telbestanden,
    _DEFAULT_VALIDATION_CFG,
    validate_raw_data,
)
from studentprognose.utils.telbestand_filenames import compile_patterns
from studentprognose.utils.weeks import DataOption

_DEFAULT_PATTERNS = compile_patterns(None)


# ---------------------------------------------------------------------------
# ValidationResult
# ---------------------------------------------------------------------------

class TestValidationResult:
    def test_defaults_are_empty(self):
        r = ValidationResult()
        assert r.hard_errors == []
        assert r.soft_errors == []
        assert r.warnings == []

    def test_append_to_lists(self):
        r = ValidationResult()
        r.hard_errors.append("fout")
        r.soft_errors.append("probleem")
        r.warnings.append("waarschuwing")
        assert len(r.hard_errors) == 1
        assert len(r.soft_errors) == 1
        assert len(r.warnings) == 1


# ---------------------------------------------------------------------------
# _check_nan_rate
# ---------------------------------------------------------------------------

class TestCheckNanRate:
    def _df(self, values):
        return pd.DataFrame({"kolom": values})

    def test_no_nans_produces_no_entries(self):
        r = ValidationResult()
        _check_nan_rate(self._df([1, 2, 3]), "kolom", "bestand.csv", 0.05, 0.30, r)
        assert not r.warnings and not r.soft_errors

    def test_below_warning_threshold_produces_no_entries(self):
        r = ValidationResult()
        _check_nan_rate(self._df([None] + [1] * 99), "kolom", "bestand.csv", 0.05, 0.30, r)
        assert not r.warnings and not r.soft_errors

    def test_above_warning_threshold_produces_warning(self):
        r = ValidationResult()
        _check_nan_rate(self._df([None] * 10 + [1] * 90), "kolom", "bestand.csv", 0.05, 0.30, r)
        assert len(r.warnings) == 1
        assert not r.soft_errors

    def test_above_error_threshold_produces_soft_error(self):
        r = ValidationResult()
        _check_nan_rate(self._df([None] * 40 + [1] * 60), "kolom", "bestand.csv", 0.05, 0.30, r)
        assert len(r.soft_errors) == 1
        assert not r.warnings

    def test_missing_column_is_ignored(self):
        r = ValidationResult()
        df = pd.DataFrame({"andere_kolom": [1, 2, 3]})
        _check_nan_rate(df, "kolom", "bestand.csv", 0.05, 0.30, r)
        assert not r.warnings and not r.soft_errors

    def test_empty_dataframe_is_ignored(self):
        r = ValidationResult()
        _check_nan_rate(pd.DataFrame({"kolom": []}), "kolom", "bestand.csv", 0.05, 0.30, r)
        assert not r.warnings and not r.soft_errors


# ---------------------------------------------------------------------------
# _check_categoricals_per_programme
# ---------------------------------------------------------------------------

class TestCheckCategoricalsPerProgramme:
    def _df(self, values, programmes=None):
        data = {"Herkomst": values}
        if programmes is not None:
            data["Groepeernaam"] = programmes
        return pd.DataFrame(data)

    def test_all_valid_produces_no_entry(self):
        r = ValidationResult()
        df = self._df(["N", "E", "R", "N"], ["A", "A", "B", "B"])
        _check_categoricals_per_programme(df, "Herkomst", ["N", "E", "R"], "Groepeernaam", "f.csv", r)
        assert not r.soft_errors

    def test_invalid_value_produces_soft_error(self):
        r = ValidationResult()
        df = self._df(["N", "X"], ["A", "B"])
        _check_categoricals_per_programme(df, "Herkomst", ["N", "E", "R"], "Groepeernaam", "f.csv", r)
        assert len(r.soft_errors) == 1
        assert "X" in r.soft_errors[0]
        assert "B" in r.soft_errors[0]

    def test_nan_values_are_ignored(self):
        r = ValidationResult()
        df = self._df(["N", None], ["A", "B"])
        _check_categoricals_per_programme(df, "Herkomst", ["N", "E", "R"], "Groepeernaam", "f.csv", r)
        assert not r.soft_errors

    def test_without_programme_column_still_reports(self):
        r = ValidationResult()
        df = pd.DataFrame({"Herkomst": ["N", "ONBEKEND"]})
        _check_categoricals_per_programme(df, "Herkomst", ["N", "E", "R"], "Groepeernaam", "f.csv", r)
        assert len(r.soft_errors) == 1


# ---------------------------------------------------------------------------
# _check_telbestand_completeness
# ---------------------------------------------------------------------------

class TestCheckTelbestandCompleteness:
    def test_consecutive_weeks_no_warning(self):
        r = ValidationResult()
        files = [f"telbestandY2024W{w:02d}.csv" for w in range(1, 10)]
        _check_telbestand_completeness(files, {}, _DEFAULT_PATTERNS, r)
        assert not r.warnings

    def test_small_gap_no_warning(self):
        r = ValidationResult()
        files = ["telbestandY2024W01.csv", "telbestandY2024W03.csv"]
        _check_telbestand_completeness(files, {}, _DEFAULT_PATTERNS, r)
        assert not r.warnings

    def test_large_gap_produces_warning(self):
        r = ValidationResult()
        files = ["telbestandY2024W01.csv", "telbestandY2024W10.csv"]
        _check_telbestand_completeness(files, {}, _DEFAULT_PATTERNS, r)
        assert len(r.warnings) == 1
        assert "2024" in r.warnings[0]

    def test_multiple_years_checked_independently(self):
        r = ValidationResult()
        files = [
            "telbestandY2023W01.csv", "telbestandY2023W02.csv",
            "telbestandY2024W01.csv", "telbestandY2024W15.csv",
        ]
        _check_telbestand_completeness(files, {}, _DEFAULT_PATTERNS, r)
        assert len(r.warnings) == 1
        assert "2024" in r.warnings[0]


# ---------------------------------------------------------------------------
# _handle_result
# ---------------------------------------------------------------------------

class TestHandleResult:
    def test_no_issues_passes_silently(self, capsys):
        r = ValidationResult()
        _handle_result(r, yes=False)
        out = capsys.readouterr().out
        assert out == ""

    def test_warning_is_printed(self, capsys):
        r = ValidationResult()
        r.warnings.append("let op dit")
        _handle_result(r, yes=False)
        assert "let op dit" in capsys.readouterr().out

    def test_hard_error_exits_with_code_1(self):
        r = ValidationResult()
        r.hard_errors.append("kritieke fout")
        with pytest.raises(SystemExit) as exc_info:
            _handle_result(r, yes=False)
        assert exc_info.value.code == 1

    def test_soft_error_with_yes_does_not_prompt(self, capsys):
        r = ValidationResult()
        r.soft_errors.append("klein probleem")
        _handle_result(r, yes=True)
        assert "--yes" in capsys.readouterr().out

    def test_soft_error_without_yes_prompts_and_j_continues(self, capsys):
        r = ValidationResult()
        r.soft_errors.append("klein probleem")
        with patch("builtins.input", return_value="j"):
            _handle_result(r, yes=False)
        assert "Doorgaan" in capsys.readouterr().out

    def test_soft_error_without_yes_prompts_and_n_exits_with_code_0(self):
        r = ValidationResult()
        r.soft_errors.append("klein probleem")
        with patch("builtins.input", return_value="n"):
            with pytest.raises(SystemExit) as exc_info:
                _handle_result(r, yes=False)
        assert exc_info.value.code == 0

    def test_soft_error_eof_exits_with_code_1(self, capsys):
        # Geen interactieve invoer (GUI/CI): er komt geen prognose, dus de
        # aanroeper moet een mislukking zien i.p.v. exitcode 0 (#322).
        r = ValidationResult()
        r.soft_errors.append("klein probleem")
        with patch("builtins.input", side_effect=EOFError):
            with pytest.raises(SystemExit) as exc_info:
                _handle_result(r, yes=False)
        assert exc_info.value.code == 1
        assert "--yes" in capsys.readouterr().out

    def test_soft_error_keyboard_interrupt_exits_with_code_0(self):
        r = ValidationResult()
        r.soft_errors.append("klein probleem")
        with (
            patch("builtins.input", side_effect=KeyboardInterrupt),
            pytest.raises(SystemExit) as exc_info,
        ):
            _handle_result(r, yes=False)
        assert exc_info.value.code == 0


# ---------------------------------------------------------------------------
# _validate_oktober unit tests
# ---------------------------------------------------------------------------

def _make_valid_oktober(path, year=2024, col_map=None):
    """Write a minimal valid oktober_bestand.xlsx to path."""
    col_map = col_map or {}
    cols = {
        "Collegejaar": year,
        "Isatcode": "56789",
        "Groepeernaam Croho": "B Opleiding",
        "Aantal eerstejaars croho": 1,
        "EER-NL-nietEER": "NL",
        "Examentype code": "Bachelor eerstejaars",
        "Aantal Hoofdinschrijvingen": 100,
    }
    # Apply institution-specific column names if provided
    renamed = {col_map.get(k, k): v for k, v in cols.items()}
    pd.DataFrame([renamed]).to_excel(path, index=False)


class TestValidateOktober:
    def _cfg(self, tmp_path, col_map=None):
        return {
            "paths": {"path_raw_october": str(tmp_path / "oktober_bestand.xlsx")},
            "validation": {},
            "columns": {"oktober": col_map or {
                "Collegejaar": "Collegejaar",
                "Isatcode": "Isatcode",
                "Groepeernaam Croho": "Groepeernaam Croho",
                "Aantal eerstejaars croho": "Aantal eerstejaars croho",
                "EER-NL-nietEER": "EER-NL-nietEER",
                "Examentype code": "Examentype code",
                "Aantal Hoofdinschrijvingen": "Aantal Hoofdinschrijvingen",
            }},
        }

    def test_valid_file_passes(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        _make_valid_oktober(tmp_path / "oktober_bestand.xlsx")
        from studentprognose.data.validation import _validate_oktober, _DEFAULT_VALIDATION_CFG
        result = ValidationResult()
        cfg = self._cfg(tmp_path)
        validation_cfg = {**_DEFAULT_VALIDATION_CFG, **cfg.get("validation", {})}
        _validate_oktober(str(tmp_path), cfg["paths"], validation_cfg, cfg["columns"], result)
        assert not result.hard_errors
        assert not result.soft_errors

    def test_missing_file_returns_silently(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        from studentprognose.data.validation import _validate_oktober, _DEFAULT_VALIDATION_CFG
        result = ValidationResult()
        cfg = self._cfg(tmp_path)
        validation_cfg = {**_DEFAULT_VALIDATION_CFG}
        _validate_oktober(str(tmp_path), cfg["paths"], validation_cfg, cfg["columns"], result)
        assert not result.hard_errors
        assert not result.warnings

    def test_missing_column_produces_hard_error(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        pd.DataFrame({"Collegejaar": [2024]}).to_excel(
            tmp_path / "oktober_bestand.xlsx", index=False
        )
        from studentprognose.data.validation import _validate_oktober, _DEFAULT_VALIDATION_CFG
        result = ValidationResult()
        cfg = self._cfg(tmp_path)
        validation_cfg = {**_DEFAULT_VALIDATION_CFG}
        _validate_oktober(str(tmp_path), cfg["paths"], validation_cfg, cfg["columns"], result)
        assert len(result.hard_errors) == 1
        assert "ontbrekende kolommen" in result.hard_errors[0]

    def test_out_of_range_collegejaar_produces_soft_error(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        _make_valid_oktober(tmp_path / "oktober_bestand.xlsx", year=1990)
        from studentprognose.data.validation import _validate_oktober, _DEFAULT_VALIDATION_CFG
        result = ValidationResult()
        cfg = self._cfg(tmp_path)
        validation_cfg = {**_DEFAULT_VALIDATION_CFG}
        _validate_oktober(str(tmp_path), cfg["paths"], validation_cfg, cfg["columns"], result)
        assert len(result.soft_errors) == 1
        assert "1990" in result.soft_errors[0]

    def test_year_displayed_as_int_not_float(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        _make_valid_oktober(tmp_path / "oktober_bestand.xlsx", year=1990)
        from studentprognose.data.validation import _validate_oktober, _DEFAULT_VALIDATION_CFG
        result = ValidationResult()
        cfg = self._cfg(tmp_path)
        validation_cfg = {**_DEFAULT_VALIDATION_CFG}
        _validate_oktober(str(tmp_path), cfg["paths"], validation_cfg, cfg["columns"], result)
        assert "1990.0" not in result.soft_errors[0]
        assert "1990" in result.soft_errors[0]

    def test_institution_specific_column_names_pass(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        col_map = {
            "Collegejaar": "Academic Year",
            "Isatcode": "CROHO code",
            "Groepeernaam Croho": "Programme",
            "Aantal eerstejaars croho": "First Year Count",
            "EER-NL-nietEER": "Origin",
            "Examentype code": "Exam Type",
            "Aantal Hoofdinschrijvingen": "Enrolments",
        }
        _make_valid_oktober(tmp_path / "oktober_bestand.xlsx", col_map=col_map)
        from studentprognose.data.validation import _validate_oktober, _DEFAULT_VALIDATION_CFG
        result = ValidationResult()
        cfg = self._cfg(tmp_path, col_map=col_map)
        validation_cfg = {**_DEFAULT_VALIDATION_CFG}
        _validate_oktober(str(tmp_path), cfg["paths"], validation_cfg, cfg["columns"], result)
        assert not result.hard_errors


# ---------------------------------------------------------------------------
# validate_raw_data integration (file-based with tmp_path)
# ---------------------------------------------------------------------------

def _make_valid_telbestand(path, year=2024, week=1):
    df = pd.DataFrame({
        "Studiejaar": [year],
        "Isatcode": ["12345"],
        "Groepeernaam": ["B Opleiding"],
        "Aantal": [10],
        "meercode_V": [2],
        "Status": ["V"],
        "Herinschrijving": ["N"],
        "Hogerejaars": ["N"],
        "Herkomst": ["N"],
    })
    df.to_csv(path, sep=";", index=False)


def _make_configuration(tmp_path, telbestanden_dir, with_individueel=False, with_oktober=False,
                        individueel_col_map=None, oktober_col_map=None):
    cfg = {
        "paths": {
            "path_raw_telbestanden": str(telbestanden_dir),
            "path_raw_individueel": str(tmp_path / "individuele_aanmelddata.csv") if with_individueel else "nonexistent.csv",
            "path_raw_october": str(tmp_path / "oktober_bestand.xlsx") if with_oktober else "nonexistent.xlsx",
        },
        "validation": {},
        "columns": {
            "individual": individueel_col_map or {
                "Collegejaar": "Collegejaar",
                "Croho": "Croho",
                "Inschrijfstatus": "Inschrijfstatus",
                "Datum Verzoek Inschr": "Datum Verzoek Inschr",
            },
            "oktober": oktober_col_map or {
                "Collegejaar": "Collegejaar",
                "Groepeernaam Croho": "Groepeernaam Croho",
                "Aantal eerstejaars croho": "Aantal eerstejaars croho",
                "EER-NL-nietEER": "EER-NL-nietEER",
                "Examentype code": "Examentype code",
                "Aantal Hoofdinschrijvingen": "Aantal Hoofdinschrijvingen",
            },
        },
    }
    if with_individueel:
        col_map = cfg["columns"]["individual"]
        pd.DataFrame({
            col_map.get("Collegejaar", "Collegejaar"): [2024],
            col_map.get("Croho", "Croho"): ["12345"],
            col_map.get("Inschrijfstatus", "Inschrijfstatus"): ["Ingeschreven"],
            col_map.get("Datum Verzoek Inschr", "Datum Verzoek Inschr"): ["2024-01-01"],
        }).to_csv(tmp_path / "individuele_aanmelddata.csv", sep=";", index=False)
    return cfg


class TestValidateRawDataIntegration:
    def test_valid_data_passes(self, tmp_path, monkeypatch):
        telbestanden_dir = tmp_path / "telbestanden"
        telbestanden_dir.mkdir()
        _make_valid_telbestand(telbestanden_dir / "telbestandY2024W01.csv")
        cfg = _make_configuration(tmp_path, telbestanden_dir)
        monkeypatch.chdir(tmp_path)
        validate_raw_data(cfg, yes=True, data_option=DataOption.CUMULATIVE)

    def test_missing_telbestanden_dir_exits(self, tmp_path, monkeypatch):
        cfg = _make_configuration(tmp_path, tmp_path / "nonexistent")
        monkeypatch.chdir(tmp_path)
        with pytest.raises(SystemExit):
            validate_raw_data(cfg, yes=True)

    def test_missing_column_in_telbestand_exits(self, tmp_path, monkeypatch):
        telbestanden_dir = tmp_path / "telbestanden"
        telbestanden_dir.mkdir()
        pd.DataFrame({"Studiejaar": [2024], "Isatcode": ["12345"]}).to_csv(
            telbestanden_dir / "telbestandY2024W01.csv", sep=";", index=False
        )
        cfg = _make_configuration(tmp_path, telbestanden_dir)
        monkeypatch.chdir(tmp_path)
        with pytest.raises(SystemExit):
            validate_raw_data(cfg, yes=True)

    def test_invalid_herkomst_prompts_and_n_exits(self, tmp_path, monkeypatch):
        telbestanden_dir = tmp_path / "telbestanden"
        telbestanden_dir.mkdir()
        df = pd.DataFrame({
            "Studiejaar": [2024],
            "Isatcode": ["12345"],
            "Groepeernaam": ["B Opleiding"],
            "Aantal": [10],
            "meercode_V": [2],
            "Status": ["V"],
            "Herinschrijving": ["N"],
            "Hogerejaars": ["N"],
            "Herkomst": ["ONBEKEND"],
        })
        df.to_csv(telbestanden_dir / "telbestandY2024W01.csv", sep=";", index=False)
        cfg = _make_configuration(tmp_path, telbestanden_dir)
        monkeypatch.chdir(tmp_path)
        with patch("builtins.input", return_value="n"):
            with pytest.raises(SystemExit):
                validate_raw_data(cfg, yes=False, data_option=DataOption.CUMULATIVE)

    def test_yes_flag_skips_prompt_for_soft_errors(self, tmp_path, monkeypatch):
        telbestanden_dir = tmp_path / "telbestanden"
        telbestanden_dir.mkdir()
        df = pd.DataFrame({
            "Studiejaar": [2024],
            "Isatcode": ["12345"],
            "Groepeernaam": ["B Opleiding"],
            "Aantal": [10],
            "meercode_V": [2],
            "Status": ["V"],
            "Herinschrijving": ["N"],
            "Hogerejaars": ["N"],
            "Herkomst": ["ONBEKEND"],
        })
        df.to_csv(telbestanden_dir / "telbestandY2024W01.csv", sep=";", index=False)
        cfg = _make_configuration(tmp_path, telbestanden_dir)
        monkeypatch.chdir(tmp_path)
        validate_raw_data(cfg, yes=True, data_option=DataOption.CUMULATIVE)

    def test_whitespace_in_herkomst_produces_warning_not_error(self, tmp_path, monkeypatch):
        telbestanden_dir = tmp_path / "telbestanden"
        telbestanden_dir.mkdir()
        df = pd.DataFrame({
            "Studiejaar": [2024],
            "Isatcode": ["12345"],
            "Groepeernaam": ["B Opleiding"],
            "Aantal": [10],
            "meercode_V": [2],
            "Status": ["V"],
            "Herinschrijving": ["N"],
            "Hogerejaars": ["N"],
            "Herkomst": ["N "],  # trailing whitespace
        })
        df.to_csv(telbestanden_dir / "telbestandY2024W01.csv", sep=";", index=False)
        cfg = _make_configuration(tmp_path, telbestanden_dir)
        monkeypatch.chdir(tmp_path)
        validate_raw_data(cfg, yes=True, data_option=DataOption.CUMULATIVE)

    def test_string_studiejaar_produces_warning_not_error(self, tmp_path, monkeypatch):
        telbestanden_dir = tmp_path / "telbestanden"
        telbestanden_dir.mkdir()
        df = pd.DataFrame({
            "Studiejaar": ["2024"],  # string instead of int
            "Isatcode": ["12345"],
            "Groepeernaam": ["B Opleiding"],
            "Aantal": [10],
            "meercode_V": [2],
            "Status": ["V"],
            "Herinschrijving": ["N"],
            "Hogerejaars": ["N"],
            "Herkomst": ["N"],
        })
        df.to_csv(telbestanden_dir / "telbestandY2024W01.csv", sep=";", index=False)
        cfg = _make_configuration(tmp_path, telbestanden_dir)
        monkeypatch.chdir(tmp_path)
        validate_raw_data(cfg, yes=True, data_option=DataOption.CUMULATIVE)

    def test_institution_specific_column_names_in_individueel(self, tmp_path, monkeypatch):
        telbestanden_dir = tmp_path / "telbestanden"
        telbestanden_dir.mkdir()
        _make_valid_telbestand(telbestanden_dir / "telbestandY2024W01.csv")

        col_map = {
            "Collegejaar": "Academic Year",
            "Croho": "Programme Code",
            "Inschrijfstatus": "Status",
            "Datum Verzoek Inschr": "Request Date",
        }
        cfg = _make_configuration(tmp_path, telbestanden_dir, with_individueel=True,
                                  individueel_col_map=col_map)
        monkeypatch.chdir(tmp_path)
        validate_raw_data(cfg, yes=True)

    def test_canonical_column_names_in_individueel_fail_when_mapped(self, tmp_path, monkeypatch):
        """If config maps 'Collegejaar' → 'Academic Year' but file still has 'Collegejaar', it fails."""
        telbestanden_dir = tmp_path / "telbestanden"
        telbestanden_dir.mkdir()
        _make_valid_telbestand(telbestanden_dir / "telbestandY2024W01.csv")

        col_map = {
            "Collegejaar": "Academic Year",
            "Croho": "Croho",
            "Inschrijfstatus": "Inschrijfstatus",
            "Datum Verzoek Inschr": "Datum Verzoek Inschr",
        }
        cfg = _make_configuration(tmp_path, telbestanden_dir, with_individueel=False,
                                  individueel_col_map=col_map)
        # Write file with canonical names, but mapping expects 'Academic Year'
        pd.DataFrame({
            "Collegejaar": [2024], "Croho": ["12345"],
            "Inschrijfstatus": ["Ingeschreven"], "Datum Verzoek Inschr": ["2024-01-01"],
        }).to_csv(tmp_path / "individuele_aanmelddata.csv", sep=";", index=False)
        cfg["paths"]["path_raw_individueel"] = str(tmp_path / "individuele_aanmelddata.csv")
        monkeypatch.chdir(tmp_path)
        with pytest.raises(SystemExit):
            validate_raw_data(cfg, yes=True)

    def test_individual_mode_skips_missing_telbestanden(self, tmp_path, monkeypatch, capsys):
        cfg = _make_configuration(tmp_path, tmp_path / "nonexistent_dir", with_individueel=True)
        monkeypatch.chdir(tmp_path)
        validate_raw_data(cfg, yes=True, data_option=DataOption.INDIVIDUAL)
        out = capsys.readouterr().out
        assert "Telbestanden-map niet gevonden" not in out

    def test_cumulative_mode_skips_missing_individueel(self, tmp_path, monkeypatch, capsys):
        telbestanden_dir = tmp_path / "telbestanden"
        telbestanden_dir.mkdir()
        _make_valid_telbestand(telbestanden_dir / "telbestandY2024W01.csv")
        cfg = _make_configuration(tmp_path, telbestanden_dir, with_individueel=False)
        monkeypatch.chdir(tmp_path)
        validate_raw_data(cfg, yes=True, data_option=DataOption.CUMULATIVE)
        out = capsys.readouterr().out
        assert "Individuele aanmelddata niet gevonden" not in out

    def test_missing_telbestanden_in_both_mode_hints_at_individual(self, tmp_path, monkeypatch, capsys):
        cfg = _make_configuration(tmp_path, tmp_path / "nonexistent_dir", with_individueel=True)
        monkeypatch.chdir(tmp_path)
        with pytest.raises(SystemExit):
            validate_raw_data(cfg, yes=True, data_option=DataOption.BOTH_DATASETS)
        out = capsys.readouterr().out
        assert "Telbestanden-map niet gevonden" in out
        assert "-d individual" in out

    def test_missing_individueel_in_both_mode_hints_at_cumulative(self, tmp_path, monkeypatch, capsys):
        telbestanden_dir = tmp_path / "telbestanden"
        telbestanden_dir.mkdir()
        _make_valid_telbestand(telbestanden_dir / "telbestandY2024W01.csv")
        cfg = _make_configuration(tmp_path, telbestanden_dir, with_individueel=False)
        monkeypatch.chdir(tmp_path)
        with pytest.raises(SystemExit):
            validate_raw_data(cfg, yes=True, data_option=DataOption.BOTH_DATASETS)
        out = capsys.readouterr().out
        assert "Individuele aanmelddata niet gevonden" in out
        assert "-d cumulative" in out


# ---------------------------------------------------------------------------
# _required_files_for
# ---------------------------------------------------------------------------

class TestRequiredFilesFor:
    def test_none_requires_both(self):
        assert _required_files_for(None) == (True, True)

    def test_both_datasets_requires_both(self):
        assert _required_files_for(DataOption.BOTH_DATASETS) == (True, True)

    def test_individual_requires_only_individueel(self):
        assert _required_files_for(DataOption.INDIVIDUAL) == (False, True)

    def test_cumulative_requires_only_telbestanden(self):
        assert _required_files_for(DataOption.CUMULATIVE) == (True, False)

    def test_cwf_requires_only_telbestanden(self):
        assert _required_files_for(DataOption.CWF) == (True, False)


class TestCheckOktoberRequirement:
    """CWF is de standaard (#332): zonder oktobertelling meteen een harde fout met hint."""

    def _paths(self, tmp_path, raw=False, counts=False):
        oktober = tmp_path / "oktober_bestand.xlsx"
        student_counts = tmp_path / "student_count_first-years.xlsx"
        if raw:
            oktober.write_text("dummy")
        if counts:
            student_counts.write_text("dummy")
        return {
            "path_raw_october": str(oktober),
            "path_student_count_first-years": str(student_counts),
        }

    def test_missing_oktober_with_cwf_is_hard_error_with_hint(self, tmp_path):
        result = ValidationResult()
        _check_oktober_requirement(str(tmp_path), self._paths(tmp_path), DataOption.CWF, result)
        assert len(result.hard_errors) == 1
        msg = result.hard_errors[0]
        assert "Oktoberbestand niet gevonden" in msg
        # Zonder oktobertelling werkt alleen het individuele spoor: daar wijst de hint naar.
        assert "`-d i`" in msg
        assert "`-d c`" not in msg
        assert result.soft_errors == [] and result.warnings == []

    @pytest.mark.parametrize("raw, counts", [(True, False), (False, True)])
    def test_raw_or_processed_counts_satisfy_cwf(self, tmp_path, raw, counts):
        # Zelf aangeleverde/eerder verwerkte studentaantallen in data/input/ volstaan ook.
        result = ValidationResult()
        _check_oktober_requirement(
            str(tmp_path), self._paths(tmp_path, raw=raw, counts=counts), DataOption.CWF, result
        )
        assert result.hard_errors == [] and result.warnings == []

    @pytest.mark.parametrize("option", [DataOption.CUMULATIVE, DataOption.BOTH_DATASETS])
    def test_missing_oktober_warns_for_cumulative_tracks(self, tmp_path, option):
        # Het cumulatieve spoor draait zonder oktobertelling, maar voorspelt dan niets.
        result = ValidationResult()
        _check_oktober_requirement(str(tmp_path), self._paths(tmp_path), option, result)
        assert result.hard_errors == []
        assert len(result.warnings) == 1
        assert "geen prognoses" in result.warnings[0]

    @pytest.mark.parametrize("option", [DataOption.INDIVIDUAL, None])
    def test_missing_oktober_is_fine_for_individual(self, tmp_path, option):
        result = ValidationResult()
        _check_oktober_requirement(str(tmp_path), self._paths(tmp_path), option, result)
        assert result.hard_errors == [] and result.warnings == []

    def test_validate_raw_data_exits_1_without_oktober_for_cwf(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        tel_dir = tmp_path / "data" / "input_raw" / "telbestanden"
        tel_dir.mkdir(parents=True)
        cfg = {
            "paths": {
                "path_raw_telbestanden": "data/input_raw/telbestanden",
                "path_raw_individueel": "data/input_raw/individuele_aanmelddata.csv",
                "path_raw_october": "data/input_raw/oktober_bestand.xlsx",
                "path_student_count_first-years": "data/input/student_count_first-years.xlsx",
            }
        }
        with pytest.raises(SystemExit) as exc:
            validate_raw_data(cfg, yes=True, data_option=DataOption.CWF)
        assert exc.value.code == 1
        assert "Oktoberbestand niet gevonden" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Unit tests for new helpers
# ---------------------------------------------------------------------------

class TestResolveColumn:
    def test_returns_mapped_name(self):
        assert _resolve_column("Collegejaar", {"Collegejaar": "Academic Year"}) == "Academic Year"

    def test_returns_canonical_when_not_in_map(self):
        assert _resolve_column("Collegejaar", {}) == "Collegejaar"

    def test_returns_canonical_when_mapping_is_identity(self):
        assert _resolve_column("Collegejaar", {"Collegejaar": "Collegejaar"}) == "Collegejaar"


class TestNormalizeSeries:
    def test_strips_whitespace(self):
        s = pd.Series(["N ", " E", " R "])
        normalized, was_changed = _normalize_series(s)
        assert list(normalized) == ["N", "E", "R"]
        assert was_changed is True

    def test_clean_series_not_changed(self):
        s = pd.Series(["N", "E", "R"])
        _, was_changed = _normalize_series(s)
        assert was_changed is False

    def test_non_string_series_returned_as_is(self):
        s = pd.Series([1, 2, 3])
        normalized, was_changed = _normalize_series(s)
        assert was_changed is False
        assert list(normalized) == [1, 2, 3]

    def test_nan_not_treated_as_changed(self):
        s = pd.Series(["N", None])
        _, was_changed = _normalize_series(s)
        assert was_changed is False


class TestCoerceToNumeric:
    def test_already_numeric_not_coerced(self):
        s = pd.Series([2024, 2025])
        result, was_coerced = _coerce_to_numeric(s)
        assert was_coerced is False
        assert list(result) == [2024, 2025]

    def test_string_integers_coerced(self):
        s = pd.Series(["2024", "2025"])
        result, was_coerced = _coerce_to_numeric(s)
        assert was_coerced is True
        assert list(result) == [2024.0, 2025.0]

    def test_dutch_decimal_notation_coerced(self):
        s = pd.Series(["2.024", "2.025"])
        result, was_coerced = _coerce_to_numeric(s)
        assert was_coerced is True
        assert list(result) == [2024.0, 2025.0]

    def test_unparseable_becomes_nan(self):
        s = pd.Series(["abc", "2024"])
        result, was_coerced = _coerce_to_numeric(s)
        assert was_coerced is True
        assert pd.isna(result.iloc[0])
        assert result.iloc[1] == 2024.0


# ---------------------------------------------------------------------------
# _check_file_presence
# ---------------------------------------------------------------------------

class TestCheckFilePresence:
    def test_all_present(self, tmp_path):
        tel_dir = tmp_path / "telbestanden"
        tel_dir.mkdir()
        (tel_dir / "telbestandY2024W01.csv").write_text("dummy")
        (tmp_path / "individuele_aanmelddata.csv").write_text("dummy")
        (tmp_path / "oktober_bestand.xlsx").write_text("dummy")

        paths = {
            "path_raw_telbestanden": str(tel_dir),
            "path_raw_individueel": str(tmp_path / "individuele_aanmelddata.csv"),
            "path_raw_october": str(tmp_path / "oktober_bestand.xlsx"),
        }
        files = _check_file_presence(str(tmp_path), paths)
        assert all(f[1] for f in files)

    def test_all_missing(self, tmp_path):
        paths = {
            "path_raw_telbestanden": str(tmp_path / "telbestanden"),
            "path_raw_individueel": str(tmp_path / "individuele_aanmelddata.csv"),
            "path_raw_october": str(tmp_path / "oktober_bestand.xlsx"),
        }
        files = _check_file_presence(str(tmp_path), paths)
        assert not any(f[1] for f in files)

    def test_telbestanden_dir_exists_but_empty(self, tmp_path):
        tel_dir = tmp_path / "telbestanden"
        tel_dir.mkdir()

        paths = {
            "path_raw_telbestanden": str(tel_dir),
            "path_raw_individueel": str(tmp_path / "nonexistent.csv"),
            "path_raw_october": str(tmp_path / "nonexistent.xlsx"),
        }
        files = _check_file_presence(str(tmp_path), paths)
        assert files[0][1] is False

    def test_telbestanden_dir_with_wrong_filenames(self, tmp_path):
        tel_dir = tmp_path / "telbestanden"
        tel_dir.mkdir()
        (tel_dir / "random_file.csv").write_text("dummy")

        paths = {
            "path_raw_telbestanden": str(tel_dir),
            "path_raw_individueel": str(tmp_path / "nonexistent.csv"),
            "path_raw_october": str(tmp_path / "nonexistent.xlsx"),
        }
        files = _check_file_presence(str(tmp_path), paths)
        assert files[0][1] is False

    def test_empty_oktober_path(self, tmp_path):
        paths = {
            "path_raw_telbestanden": str(tmp_path / "telbestanden"),
            "path_raw_individueel": str(tmp_path / "nonexistent.csv"),
            "path_raw_october": "",
        }
        files = _check_file_presence(str(tmp_path), paths)
        assert files[2][1] is False

    def test_uses_default_paths_when_keys_missing(self, tmp_path):
        files = _check_file_presence(str(tmp_path), {})
        assert len(files) == 3
        assert "telbestanden" in files[0][0]
        assert "individuele_aanmelddata" in files[1][0]
        assert "oktober_bestand" in files[2][0]


# ---------------------------------------------------------------------------
# _print_file_overview
# ---------------------------------------------------------------------------

class TestPrintFileOverview:
    def test_all_present_shows_alle_beschikbaar(self, tmp_path, capsys):
        tel_dir = tmp_path / "telbestanden"
        tel_dir.mkdir()
        (tel_dir / "telbestandY2024W01.csv").write_text("dummy")
        (tmp_path / "individuele_aanmelddata.csv").write_text("dummy")
        (tmp_path / "oktober_bestand.xlsx").write_text("dummy")

        paths = {
            "path_raw_telbestanden": str(tel_dir),
            "path_raw_individueel": str(tmp_path / "individuele_aanmelddata.csv"),
            "path_raw_october": str(tmp_path / "oktober_bestand.xlsx"),
        }
        _print_file_overview(str(tmp_path), paths)
        out = capsys.readouterr().out
        assert "Alle bestanden aanwezig" in out
        assert "Beschikbare modi" not in out

    def test_missing_individueel_shows_modes(self, tmp_path, capsys):
        tel_dir = tmp_path / "telbestanden"
        tel_dir.mkdir()
        (tel_dir / "telbestandY2024W01.csv").write_text("dummy")

        paths = {
            "path_raw_telbestanden": str(tel_dir),
            "path_raw_individueel": str(tmp_path / "nonexistent.csv"),
            "path_raw_october": str(tmp_path / "nonexistent.xlsx"),
        }
        _print_file_overview(str(tmp_path), paths)
        out = capsys.readouterr().out
        assert "Beschikbare modi" in out
        assert "-d cumulative" in out
        assert "-d individual" in out
        assert "-d both" in out
        assert "ontbreekt" in out
        # CWF staat als standaard bovenaan de modi.
        assert "-d cwf (standaard)" in out
        assert out.index("-d cwf (standaard)") < out.index("-d cumulative ")

    def test_missing_oktober_marks_cwf_and_cumulative_unavailable(self, tmp_path, capsys):
        # Zonder oktobertelling hebben CWF en het cumulatieve spoor niets om van te
        # leren; alleen -d individual blijft beschikbaar (#332).
        tel_dir = tmp_path / "telbestanden"
        tel_dir.mkdir()
        (tel_dir / "telbestandY2024W01.csv").write_text("dummy")
        (tmp_path / "individuele_aanmelddata.csv").write_text("dummy")

        paths = {
            "path_raw_telbestanden": str(tel_dir),
            "path_raw_individueel": str(tmp_path / "individuele_aanmelddata.csv"),
            "path_raw_october": str(tmp_path / "oktober_bestand.xlsx"),
        }
        _print_file_overview(str(tmp_path), paths)
        lines = {
            line.strip().split("  ")[0]: line
            for line in re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out).splitlines()
            if line.strip().startswith("-d ")
        }
        assert "✗" in lines["-d cwf (standaard)"]
        assert "✗" in lines["-d cumulative"]
        assert "✗" in lines["-d both"]
        assert "✓" in lines["-d individual"]

    def test_missing_telbestanden_marks_cumulative_unavailable(self, tmp_path, capsys):
        (tmp_path / "individuele_aanmelddata.csv").write_text("dummy")

        paths = {
            "path_raw_telbestanden": str(tmp_path / "telbestanden"),
            "path_raw_individueel": str(tmp_path / "individuele_aanmelddata.csv"),
            "path_raw_october": "",
        }
        _print_file_overview(str(tmp_path), paths)
        out = capsys.readouterr().out
        assert "Beschikbare modi" in out

    def test_no_ansi_when_not_tty(self, tmp_path, capsys, monkeypatch):
        monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
        tel_dir = tmp_path / "telbestanden"
        tel_dir.mkdir()
        (tel_dir / "telbestandY2024W01.csv").write_text("dummy")

        paths = {
            "path_raw_telbestanden": str(tel_dir),
            "path_raw_individueel": str(tmp_path / "nonexistent.csv"),
            "path_raw_october": "",
        }
        _print_file_overview(str(tmp_path), paths)
        out = capsys.readouterr().out
        assert "\033[" not in out


class TestValidateUvaSqlTelbestand:
    """Validatie van het UvA SQL-formaat: komma-gescheiden, geen Groepeernaam,
    programme_column valt terug op Isatcode (issue #231)."""

    _UVA_COLUMNS = [
        "HBO_WO", "Brincode", "Brin_volgnr", "Isatcode", "Type_HO", "Opl_vorm",
        "Voertaal", "Studiejaar", "Fixus", "Maand", "Herkomst", "Geslacht",
        "meercode_V", "meercode_A", "Status", "Hogerejaars", "Herinschrijving",
        "1cHO_L", "1cHO_K", "Aantal", "etl_ingestion_timestamp", "etl_is_deleted",
    ]

    def _uva_validation_cfg(self):
        return {
            **_DEFAULT_VALIDATION_CFG,
            "telbestand": {
                **_DEFAULT_VALIDATION_CFG["telbestand"],
                "separator": ",",
                "programme_column": "Isatcode",
                "required_columns": [
                    "Studiejaar", "Isatcode", "Aantal", "meercode_V",
                    "Status", "Herinschrijving", "Hogerejaars", "Herkomst",
                ],
                "herkomst_allowed": ["N", "E", "R", "O"],
            },
        }

    def _write(self, tel_dir):
        rows = [
            {
                "HBO_WO": "W", "Brincode": "21PE", "Brin_volgnr": 0, "Isatcode": 30029,
                "Type_HO": "B", "Opl_vorm": 1, "Voertaal": 2, "Studiejaar": 2026,
                "Fixus": "N", "Maand": 9, "Herkomst": "N", "Geslacht": "M",
                "meercode_V": 2, "meercode_A": 0, "Status": "V", "Hogerejaars": "N",
                "Herinschrijving": "N", "1cHO_L": 1, "1cHO_K": 1, "Aantal": 40,
                "etl_ingestion_timestamp": "2026-06-10", "etl_is_deleted": 0,
            }
        ]
        pd.DataFrame(rows, columns=self._UVA_COLUMNS).to_csv(
            tel_dir / "telbestand_sl_20260525_v34_2026.csv", sep=",", index=False
        )

    def test_uva_format_validates_without_hard_errors(self, tmp_path):
        tel_dir = tmp_path / "uva_telbestanden"
        tel_dir.mkdir()
        self._write(tel_dir)

        paths = {"path_raw_telbestanden": str(tel_dir)}
        patterns = compile_patterns(
            {"telbestand_filename_patterns": ["telbestand_sl_{date}_v{volgnummer}_{year}"]}
        )
        result = ValidationResult()
        _validate_telbestanden(
            str(tmp_path), paths, self._uva_validation_cfg(), patterns, result, required=True
        )
        # Geen "kan bestand niet lezen" of "ontbrekende kolommen: Groepeernaam".
        assert result.hard_errors == []

    def test_default_separator_misparses_uva_and_errors(self, tmp_path):
        """Met de legacy ';'-separator misparse't het komma-bestand → harde fout.
        Bewijst dat de configureerbare separator load-bearing is."""
        tel_dir = tmp_path / "uva_telbestanden"
        tel_dir.mkdir()
        self._write(tel_dir)

        paths = {"path_raw_telbestanden": str(tel_dir)}
        patterns = compile_patterns(
            {"telbestand_filename_patterns": ["telbestand_sl_{date}_v{volgnummer}_{year}"]}
        )
        result = ValidationResult()
        # Default validation cfg gebruikt separator ';' en eist Groepeernaam.
        _validate_telbestanden(
            str(tmp_path), paths, dict(_DEFAULT_VALIDATION_CFG), patterns, result, required=True
        )
        assert result.hard_errors  # ontbrekende kolommen, want ';' splitst niet
