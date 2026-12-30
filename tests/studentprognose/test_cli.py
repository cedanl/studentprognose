import pytest
from studentprognose.cli import _expand_slices, parse_args
from studentprognose.utils.weeks import DataOption


class TestExpandSlices:
    def test_single_value(self):
        assert _expand_slices(["10"]) == [10]

    def test_range(self):
        assert _expand_slices(["10", ":", "13"]) == [10, 11, 12, 13]

    def test_compact_range(self):
        assert _expand_slices(["10:13"]) == [10, 11, 12, 13]

    def test_multiple_values(self):
        assert _expand_slices(["5", "10", "15"]) == [5, 10, 15]

    def test_mixed(self):
        assert _expand_slices(["1:3", "10"]) == [1, 2, 3, 10]


class TestParseArgs:
    def test_defaults(self):
        import datetime

        cfg = parse_args(["prog"])
        # De CLI rekent in week 53 met week 52.
        assert cfg.weeks == [min(datetime.date.today().isocalendar()[1], 52)]
        assert cfg.noetl is False

    def test_default_dataset_is_cwf(self):
        # Sinds #332 is CWF de standaard als -d ontbreekt (was: -d b).
        cfg = parse_args(["prog"])
        assert cfg.data_option == DataOption.CWF
        assert cfg.dataset_specified is False

    def test_pipeline_config_default_matches_cli_default(self):
        from studentprognose.cli import DEFAULT_DATA_OPTION, PipelineConfig

        assert DEFAULT_DATA_OPTION == DataOption.CWF
        assert PipelineConfig().data_option == DEFAULT_DATA_OPTION

    @pytest.mark.parametrize(
        "flag, expected",
        [
            ("b", DataOption.BOTH_DATASETS),
            ("both", DataOption.BOTH_DATASETS),
            ("c", DataOption.CUMULATIVE),
            ("i", DataOption.INDIVIDUAL),
            ("cwf", DataOption.CWF),
        ],
    )
    def test_explicit_dataset_still_works(self, flag, expected):
        # Bestaande scripts met -d c / -d b moeten blijven werken.
        cfg = parse_args(["prog", "-d", flag])
        assert cfg.data_option == expected
        assert cfg.dataset_specified is True

    def test_help_lists_cwf_first_as_default(self, capsys):
        with pytest.raises(SystemExit) as exc:
            parse_args(["prog", "--help"])
        assert exc.value.code == 0
        out = " ".join(capsys.readouterr().out.split())
        assert "Model: cwf (default" in out
        assert out.index("cwf (default") < out.index("c|cumulative")
        assert "ensemble van beide, default" not in out

    def test_week_flag(self):
        cfg = parse_args(["prog", "-w", "10"])
        assert cfg.weeks == [10]
        assert cfg.weeks_specified is True

    def test_week_range(self):
        cfg = parse_args(["prog", "-w", "10:12"])
        assert cfg.weeks == [10, 11, 12]

    def test_year_flag(self):
        cfg = parse_args(["prog", "-y", "2025"])
        assert cfg.years == [2025]

    def test_noetl_flag(self):
        cfg = parse_args(["prog", "--noetl"])
        assert cfg.noetl is True

    def test_ci_flag(self):
        cfg = parse_args(["prog", "--ci", "test", "5"])
        assert cfg.ci_test_n == 5

    def test_ci_invalid_raises(self):
        with pytest.raises(SystemExit) as exc:
            parse_args(["prog", "--ci", "invalid", "5"])
        assert exc.value.code != 0

    def test_dataset_cumulative(self):
        from studentprognose.utils.weeks import DataOption

        cfg = parse_args(["prog", "-d", "c"])
        assert cfg.data_option == DataOption.CUMULATIVE

    def test_init_command_in_parse_args(self):
        cfg = parse_args(["prog", "init"])
        assert cfg.command == "init"

    def test_tune_command_in_parse_args(self):
        cfg = parse_args(["prog", "tune", "-d", "c"])
        assert cfg.command == "tune"
        assert cfg.data_option == DataOption.CUMULATIVE
        assert cfg.dataset_specified is True

    def test_tune_command_without_dataset(self):
        cfg = parse_args(["prog", "tune"])
        assert cfg.command == "tune"
        assert cfg.dataset_specified is False

    def test_tune_target_defaults_to_regressor(self):
        cfg = parse_args(["prog", "tune", "-d", "c"])
        assert cfg.tune_target == "regressor"

    def test_tune_target_both(self):
        cfg = parse_args(["prog", "tune", "-d", "c", "--tune-target", "both"])
        assert cfg.tune_target == "both"

    def test_tune_target_rejects_unknown(self):
        with pytest.raises(SystemExit) as exc:
            parse_args(["prog", "tune", "--tune-target", "ensemble"])
        assert exc.value.code == 2

    def test_institution_defaults_to_none(self):
        # Geen vlag = None → de config-key institution_filter blijft leidend.
        cfg = parse_args(["prog", "-w", "10"])
        assert cfg.institutions is None

    def test_institution_single(self):
        cfg = parse_args(["prog", "--institution", "21PC"])
        assert cfg.institutions == ["21PC"]

    def test_institution_multiple(self):
        cfg = parse_args(["prog", "--institution", "21PC", "00IC"])
        assert cfg.institutions == ["21PC", "00IC"]

    def test_institution_alias_inst(self):
        cfg = parse_args(["prog", "-inst", "21PC"])
        assert cfg.institutions == ["21PC"]

    def test_institution_empty_means_all(self):
        # Expliciete lege lijst overschrijft de config met "alle instellingen".
        cfg = parse_args(["prog", "--institution"])
        assert cfg.institutions == []

    def test_default_command_is_none(self):
        cfg = parse_args(["prog"])
        assert cfg.command is None

    def test_init_not_needed_for_flags(self):
        cfg = parse_args(["prog", "-w", "10"])
        assert cfg.command is None

    def test_years_specified_flag(self):
        cfg = parse_args(["prog", "-y", "2024"])
        assert cfg.years_specified is True

    def test_years_not_specified_flag(self):
        cfg = parse_args(["prog"])
        assert cfg.years_specified is False

    def test_yes_flag(self):
        cfg = parse_args(["prog", "--yes"])
        assert cfg.yes is True

    def test_yes_default_is_false(self):
        cfg = parse_args(["prog"])
        assert cfg.yes is False

    def test_dashboard_flag(self):
        cfg = parse_args(["prog", "--dashboard"])
        assert cfg.dashboard is True

    def test_dashboard_default_is_false(self):
        cfg = parse_args(["prog"])
        assert cfg.dashboard is False

    def test_no_warnings_flag(self):
        cfg = parse_args(["prog", "--no-warnings"])
        assert cfg.no_warnings is True

    def test_no_warnings_default_is_false(self):
        cfg = parse_args(["prog"])
        assert cfg.no_warnings is False

    def test_noetl_and_yes_combination(self):
        cfg = parse_args(["prog", "--noetl", "--yes"])
        assert cfg.noetl is True
        assert cfg.yes is True

    def test_week_53_accepted(self):
        cfg = parse_args(["prog", "-w", "53"])
        assert cfg.weeks == [53]
        assert cfg.weeks_specified is True

    def test_skipyears_flag(self):
        cfg = parse_args(["prog", "-sk", "2"])
        assert cfg.skip_years == 2

    def test_skipyears_default_is_zero(self):
        cfg = parse_args(["prog"])
        assert cfg.skip_years == 0

    def test_ci_invalid_exits_nonzero(self):
        with pytest.raises(SystemExit) as exc:
            parse_args(["prog", "--ci", "invalid", "5"])
        assert exc.value.code != 0

    def test_dataset_individual(self):
        cfg = parse_args(["prog", "-d", "i"])
        assert cfg.data_option == DataOption.INDIVIDUAL

    def test_dataset_cwf(self):
        cfg = parse_args(["prog", "-d", "cwf"])
        assert cfg.data_option == DataOption.CWF
        assert cfg.dataset_specified is True

    def test_benchmark_accepts_cwf(self):
        cfg = parse_args(["prog", "benchmark", "-d", "cwf"])
        assert cfg.command == "benchmark"
        assert cfg.data_option == DataOption.CWF

    def test_dataset_both(self):
        cfg = parse_args(["prog", "-d", "b"])
        assert cfg.data_option == DataOption.BOTH_DATASETS


class TestCWFMainGuards:
    """``main`` weigert combinaties die het CWF-model niet ondersteunt (exitcode 1)."""

    def test_tune_with_cwf_exits_1(self):
        from studentprognose.main import main

        with pytest.raises(SystemExit) as exc:
            main(["prog", "tune", "-d", "cwf"])
        assert exc.value.code == 1

    def test_skipyears_with_cwf_exits_1(self):
        from studentprognose.main import main

        with pytest.raises(SystemExit) as exc:
            main(["prog", "-d", "cwf", "-sk", "1"])
        assert exc.value.code == 1


def test_no_warnings_never_hides_overridden_hard_stop():
    """--no-warnings onderdrukt gewone warnings, maar nooit een [--yes]-hard stop (#322)."""
    import warnings

    from studentprognose.main import _configure_warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.resetwarnings()
        _configure_warnings(True)
        module = "studentprognose.data.prediction_validator"
        warnings.warn_explicit("gewone waarschuwing", UserWarning, "x.py", 1, module=module)
        warnings.warn_explicit("[--yes] extreme afwijking", UserWarning, "x.py", 2, module=module)
    messages = [str(w.message) for w in caught]
    assert messages == ["[--yes] extreme afwijking"]


class TestDefaultModelMessages:
    """Gedrag van main() rond de CWF-default (#332)."""

    def test_skipyears_without_dataset_exits_with_hint(self, capsys):
        from studentprognose.main import main

        with pytest.raises(SystemExit) as exc:
            main(["prog", "-sk", "1", "-y", "2024", "-w", "6"])
        assert exc.value.code == 1
        out = capsys.readouterr().out
        assert "ondersteunt geen -sk" in out
        assert "Je gaf geen -d op" in out
        assert "-d c" in out

    def test_skipyears_with_explicit_cwf_has_no_default_note(self, capsys):
        from studentprognose.main import main

        with pytest.raises(SystemExit) as exc:
            main(["prog", "-d", "cwf", "-sk", "1", "-y", "2024", "-w", "6"])
        assert exc.value.code == 1
        out = capsys.readouterr().out
        assert "ondersteunt geen -sk" in out
        assert "Je gaf geen -d op" not in out

    def test_model_choice_printed_only_for_default(self, capsys):
        from studentprognose.main import _print_model_choice

        _print_model_choice(parse_args(["prog"]))
        out = capsys.readouterr().out
        assert "Model: CWF (standaard, -d cwf)" in out
        assert "-d c" in out

        _print_model_choice(parse_args(["prog", "-w", "6", "-d", "b"]))
        assert capsys.readouterr().out == ""


def test_foutmeldingen_flag_default_none():
    assert parse_args(["studentprognose"]).error_reporting is None


@pytest.mark.parametrize("value", ["aan", "uit", "status"])
def test_foutmeldingen_flag_values(value):
    assert parse_args(["studentprognose", "--foutmeldingen", value]).error_reporting == value


def test_foutmeldingen_flag_rejects_other_values():
    with pytest.raises(SystemExit) as exc:
        parse_args(["studentprognose", "--foutmeldingen", "misschien"])
    assert exc.value.code == 2
