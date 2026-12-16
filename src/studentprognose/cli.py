import argparse
import datetime
from dataclasses import dataclass, field

from studentprognose.utils.weeks import DataOption, StudentYearPrediction

# Standaardmodel als `-d` ontbreekt. Sinds #332 is dat het CWF-model: één
# puntprognose met predictie-interval en betrouwbaarheidslabel. De andere
# sporen (-d c, -d i, -d b) blijven beschikbaar via een expliciete `-d`.
DEFAULT_DATA_OPTION = DataOption.CWF


@dataclass
class PipelineConfig:
    weeks: list = field(default_factory=list)
    years: list = field(default_factory=list)
    weeks_specified: bool = False
    years_specified: bool = False
    data_option: DataOption = DEFAULT_DATA_OPTION
    configuration_path: str = "configuration/configuration.json"
    filtering_path: str = "configuration/filtering/base.json"
    student_year_prediction: StudentYearPrediction = StudentYearPrediction.FIRST_YEARS
    dataset_specified: bool = False
    skip_years: int = 0
    ci_test_n: int | None = None
    noetl: bool = False
    yes: bool = False
    no_warnings: bool = False
    dashboard: bool = False
    command: str | None = None
    tune_target: str = "regressor"
    institutions: list | None = None
    error_reporting: str | None = None


def _expand_slices(tokens):
    """Expand a list of tokens like ['12', ':', '20'] or ['12:20'] into [12, 13, ..., 20]."""
    # First, split tokens that contain ':' without spaces (e.g. '11:15' → ['11', ':', '15'])
    expanded_tokens = []
    for token in tokens:
        if ":" in token and token != ":":
            for part in token.split(":"):
                if part:
                    expanded_tokens.append(part)
                expanded_tokens.append(":")
            expanded_tokens.pop()  # remove trailing ':'
        else:
            expanded_tokens.append(token)

    result = []
    i = 0
    while i < len(expanded_tokens):
        if i + 2 < len(expanded_tokens) and expanded_tokens[i + 1] == ":":
            start = int(expanded_tokens[i])
            end = int(expanded_tokens[i + 2])
            result.extend(range(start, end + 1))
            i += 3
        else:
            result.append(int(expanded_tokens[i]))
            i += 1
    return result


DATASET_MAP = {
    "i": DataOption.INDIVIDUAL,
    "individual": DataOption.INDIVIDUAL,
    "c": DataOption.CUMULATIVE,
    "cumulative": DataOption.CUMULATIVE,
    "b": DataOption.BOTH_DATASETS,
    "both": DataOption.BOTH_DATASETS,
    "cwf": DataOption.CWF,
}

STUDENT_YEAR_MAP = {
    "f": StudentYearPrediction.FIRST_YEARS,
    "first-years": StudentYearPrediction.FIRST_YEARS,
    "h": StudentYearPrediction.HIGHER_YEARS,
    "higher-years": StudentYearPrediction.HIGHER_YEARS,
    "v": StudentYearPrediction.VOLUME,
    "volume": StudentYearPrediction.VOLUME,
}


def parse_args(argv):
    """Parse CLI arguments and return a PipelineConfig."""
    parser = argparse.ArgumentParser(description="Student prognose pipeline")

    parser.add_argument(
        "command",
        nargs="?",
        choices=["init", "benchmark", "tune"],
        help="init       Maak een nieuwe projectmap aan met configuratie en mappenstructuur\n"
             "benchmark  Vergelijk alternatieve modellen (-d c, -d i of -d cwf verplicht)\n"
             "tune       Hyperparameter tuning voor het cumulatieve spoor (-d c verplicht)",
    )
    parser.add_argument(
        "--tune-target",
        choices=["regressor", "sarima", "both"],
        default="regressor",
        dest="tune_target",
        help="Welke trap van het cumulatieve spoor te tunen bij 'tune': "
             "regressor (stap 2, default), sarima (stap 1), of both.",
    )
    parser.add_argument("-w", "-W", "-week", nargs="*", default=None, dest="weeks")
    parser.add_argument("-y", "-Y", "-year", nargs="*", default=None, dest="years")
    parser.add_argument(
        "-d",
        "-D",
        "-dataset",
        choices=list(DATASET_MAP.keys()),
        default=None,
        dest="dataset",
        help="Model: cwf (default; confidence-weighted forecast met "
             "predictie-interval en betrouwbaarheidslabel, vraagt het oktoberbestand). "
             "Alternatieven: c|cumulative (SARIMA + XGBoost + ratio), "
             "i|individual (XGBoost per aanmelder) of b|both (ensemble van c en i).",
    )
    parser.add_argument(
        "-c",
        "-C",
        "-configuration",
        default="configuration/configuration.json",
        dest="configuration",
    )
    parser.add_argument(
        "-f", "-F", "-filtering", nargs="*", default=None, dest="filtering"
    )
    parser.add_argument(
        "--institution",
        "-institution",
        "-inst",
        nargs="*",
        default=None,
        dest="institutions",
        metavar="INSTELLING",
        help="Beperk de teldata tot één of meer instellingen (Brincode / 'Korte naam "
             "instelling'), bijv. --institution 21PC. Overschrijft de config-key "
             "'institution_filter'. Weglaten = alle instellingen (default).",
    )
    parser.add_argument(
        "-sy",
        "-SY",
        "-studentyear",
        choices=list(STUDENT_YEAR_MAP.keys()),
        default=None,
        dest="studentyear",
    )
    parser.add_argument(
        "-sk", "-SK", "-skipyears", type=int, default=0, dest="skipyears"
    )
    parser.add_argument("--ci", nargs=2, metavar=("test", "N"), default=None)
    parser.add_argument(
        "--noetl",
        action="store_true",
        help="Sla ETL én validatie over (gebruik dit alleen als de ruwe data al eerder verwerkt en gevalideerd is)",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Sla de interactieve validatieprompt over (voor geautomatiseerde runs)",
    )
    parser.add_argument(
        "--no-warnings",
        action="store_true",
        dest="no_warnings",
        help="Onderdruk UserWarning-meldingen (historisch realisme, ontbrekende lag-fallback); "
        "een met --yes overgeslagen hard stop blijft altijd zichtbaar. "
             "Gebruik dit als de warnings bekend zijn en je de uitvoer overzichtelijk wil houden.",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Genereer interactieve Plotly-dashboards in data/output/visualisations/. Standaard uit.",
    )

    parser.add_argument(
        "--foutmeldingen",
        choices=["aan", "uit", "status"],
        default=None,
        dest="error_reporting",
        help="Foutmeldingen delen met CEDA (GlitchTip) voor dit project: 'aan' of "
             "'uit' slaat je keuze op in configuration.json, 'status' toont de "
             "huidige keuze. Er wordt nooit data meegestuurd. Standaard uit.",
    )

    args = parser.parse_args(argv[1:])

    cfg = PipelineConfig()
    cfg.command = args.command
    cfg.tune_target = args.tune_target
    cfg.noetl = args.noetl
    cfg.yes = args.yes
    cfg.no_warnings = args.no_warnings
    cfg.dashboard = args.dashboard
    cfg.error_reporting = args.error_reporting

    # Configuration path — load_configuration handles missing files gracefully
    if args.configuration:
        cfg.configuration_path = args.configuration

    # Filtering path (supports multiple files via -f path1 -f path2 or -f path1 path2)
    # load_filtering handles missing files gracefully (falls back to bundled base.json)
    if args.filtering is not None:
        for path in args.filtering:
            cfg.filtering_path = path

    # Instellingsfilter (issue #200). None = geen override (config-key geldt);
    # een (evt. lege) lijst overschrijft de config: `--institution` zonder
    # waarden zet expliciet "alle instellingen".
    if args.institutions is not None:
        cfg.institutions = args.institutions

    # Dataset
    if args.dataset is not None:
        cfg.data_option = DATASET_MAP[args.dataset]
        cfg.dataset_specified = True

    # Student year prediction
    if args.studentyear is not None:
        cfg.student_year_prediction = STUDENT_YEAR_MAP[args.studentyear]

    # Skip years
    cfg.skip_years = args.skipyears

    # CI test
    if args.ci is not None:
        if args.ci[0] != "test":
            raise SystemExit(
                f"Invalid --ci argument: '{args.ci[0]}'. Usage: --ci test <N>"
            )
        try:
            cfg.ci_test_n = int(args.ci[1])
        except ValueError:
            raise SystemExit(
                f"Invalid --ci argument: '{args.ci[1]}'. Usage: --ci test <N>"
            )

    # Weeks
    if args.weeks is not None and len(args.weeks) > 0:
        cfg.weeks = _expand_slices(args.weeks)
        cfg.weeks_specified = True
    else:
        current_week = datetime.date.today().isocalendar()[1]
        if current_week > 52:
            print("Current week is week 53, check what weeknumber should be used")
            print("Now predicting for week 52")
            current_week = 52
        cfg.weeks = [current_week]
        cfg.weeks_specified = False

    # Years
    if args.years is not None and len(args.years) > 0:
        cfg.years = _expand_slices(args.years)
        cfg.years_specified = True
    else:
        current_year = datetime.date.today().year
        if not cfg.weeks_specified and cfg.weeks[0] >= 40:
            current_year += 1
        cfg.years = [current_year]
        cfg.years_specified = False

    return cfg
