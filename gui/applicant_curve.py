"""Aanmeldverloop per opleiding voor het detailvenster op Resultaten (#355).

Pure logica (geen NiceGUI). De uitvoer van een run bevat bij het CWF-model alleen
de voorspelweek; het verloop komt daarom uit het invoerbestand van het project.
De voorbewerking is die van het pakket zelf. De curve toont gewogen vooraanmelders
plus inschrijvingen, net als de invoer van het model: na de aanmelddeadline worden
vooraanmelders inschrijvingen, en zonder die laatste zou de lijn onterecht dalen.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd

from gui import hosting
from studentprognose.config import get_final_academic_week, load_defaults
from studentprognose.utils.weeks import week_sort_key

_VALUE = "Aanmeldingen"
_PARTS = ["Gewogen vooraanmelders", "Inschrijvingen"]
_KEYS = ["Croho groepeernaam", "Herkomst", "Examentype"]

#: Aantal eerdere jaren dat ter vergelijking wordt getoond.
MAX_EARLIER_YEARS = 3


@dataclass(frozen=True)
class ApplicantCurve:
    """Aanmeldverloop van één opleiding × herkomst × examentype.

    Attributes:
        years: ``{jaar: [(positie, weeknummer, aanmeldingen), ...]}``, in
            academische volgorde. ``positie`` is de plek in het academisch jaar.
        week_position: Positie van de voorspelweek.
    """

    years: dict[int, list[tuple[int, int, float]]] = field(default_factory=dict)
    week_position: int = 0


def project_dir_of(output_dir: str) -> str:
    """De projectmap waar ``<project>/data/output`` bij hoort."""
    return os.path.dirname(os.path.dirname(os.path.abspath(output_dir)))


def cumulative_path(project_dir: str, config: dict) -> str | None:
    """Pad naar het cumulatieve invoerbestand, of ``None`` als het er niet is.

    In hostmodus (#350) telt alleen een bestand binnen het project, zodat een
    pad in de configuratie nooit naar gegevens van een ander kan wijzen.
    """
    rel = (config.get("paths") or {}).get("path_cumulative") or load_defaults()[
        "paths"
    ]["path_cumulative"]
    path = os.path.join(project_dir, rel)
    if hosting.is_hosted() and not hosting.is_within(path, project_dir):
        return None
    return path if os.path.isfile(path) else None


def load_curves(path: str, *, redistribute_unknown: bool) -> pd.DataFrame:
    """Lees en bewerk het invoerbestand (gecachet tot het bestand wijzigt).

    Args:
        path: Het cumulatieve invoerbestand.
        redistribute_unknown: Verdeel herkomst *Onbekend* over de bekende
            herkomsten, zoals het CWF-model standaard doet.
    """
    return _load_curves(path, os.stat(path).st_mtime_ns, redistribute_unknown)


@lru_cache(maxsize=4)
def _load_curves(path: str, _mtime: int, redistribute_unknown: bool) -> pd.DataFrame:
    # Pas hier importeren: deze modules laden de modelbibliotheken.
    from studentprognose.strategies.cumulative import prepare_cumulative_data
    from studentprognose.strategies.cwf import redistribute_unknown_origin

    # Zelfde inleesopties als studentprognose.data.loader.
    data = prepare_cumulative_data(pd.read_csv(path, sep=";", skiprows=[1]))
    if redistribute_unknown:
        data = redistribute_unknown_origin(data)
    data = data.assign(
        **{key: data[key].astype(str) for key in _KEYS},
        **{_VALUE: data[_PARTS].fillna(0).sum(axis=1)},
    )
    return data.groupby([*_KEYS, "Collegejaar", "Weeknummer"], as_index=False)[
        _VALUE
    ].sum()


def curve_for(
    data: pd.DataFrame, row: dict, *, final_week: int
) -> ApplicantCurve | None:
    """Bouw het verloop voor één tabelrij.

    Args:
        data: Resultaat van :func:`load_curves`.
        row: Tabelrij uit :func:`gui.results_io.programme_rows`.
        final_week: Laatste week van het academisch jaar.

    Returns:
        Het verloop van het prognosejaar en hooguit :data:`MAX_EARLIER_YEARS`
        eerdere jaren, of ``None`` als er geen data voor deze rij is.
    """
    if row.get("jaar") is None or row.get("week") is None:
        return None
    mask = (
        (data["Croho groepeernaam"] == row["opleiding"])
        & (data["Herkomst"] == row["herkomst"])
        & (data["Examentype"] == row["examentype"])
        & (data["Collegejaar"] <= row["jaar"])
        & (data["Collegejaar"] >= row["jaar"] - MAX_EARLIER_YEARS)
    )
    subset = data[mask]
    if subset.empty:
        return None
    years = {}
    for year, group in subset.groupby("Collegejaar"):
        years[int(year)] = sorted(
            (week_sort_key(int(w), final_week), int(w), float(v))
            for w, v in zip(group["Weeknummer"], group[_VALUE])
            if pd.notna(v)
        )
    return ApplicantCurve(years, week_sort_key(row["week"], final_week))


def curve_for_output(
    output_dir: str, config: dict, row: dict, *, is_cwf: bool
) -> ApplicantCurve | None:
    """Zoek het invoerbestand bij een uitvoermap en bouw het verloop voor ``row``.

    Returns:
        Het verloop, of ``None`` als het invoerbestand of de opleiding ontbreekt.
    """
    path = cumulative_path(project_dir_of(output_dir), config)
    if path is None:
        return None
    params = (config.get("model_config") or {}).get("cwf_params") or {}
    redistribute = is_cwf and params.get("redistribute_unknown_origin", True)
    data = load_curves(path, redistribute_unknown=bool(redistribute))
    return curve_for(data, row, final_week=get_final_academic_week(config))
