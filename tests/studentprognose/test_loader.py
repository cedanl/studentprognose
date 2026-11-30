"""Tests voor ``data.loader.load_data`` — ontbrekende optionele bestanden."""

from studentprognose.config import load_defaults
from studentprognose.data.loader import load_data
from studentprognose.utils.weeks import DataOption


def test_missing_student_counts_load_as_none(tmp_path):
    """Zonder oktobertelling is er geen studentaantallen-bestand.

    ``load_data`` moet dan ``None`` geven in plaats van een FileNotFoundError,
    zodat ``-d cwf`` (de standaard) een duidelijke melding met alternatief kan
    tonen (#332).
    """
    cfg = load_defaults()
    cfg["paths"].update({
        "path_cumulative": "", "path_cumulative_new": "", "path_latest_cwf": "",
        "path_ensemble_weights": "",
        "path_student_count_first-years": str(tmp_path / "bestaat_niet.xlsx"),
    })

    _, _, student_counts, *_ = load_data(cfg, DataOption.CWF)

    assert student_counts is None
