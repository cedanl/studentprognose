"""Uitlezen en samenvatten van de voorspellingsoutput voor het resultatenoverzicht.

Pure logica (geen NiceGUI). De GUI toont alleen uitvoer van het CWF-model. De kolom met
de voorspelling is alleen op de voorspelweek gevuld; :func:`prediction_rows` houdt
daarom één rij per opleiding × herkomst × examentype over per voorspeld jaar en week.
Bij een run met meerdere jaren of weken kiest :func:`select_moment` er één (#355).
"""

from __future__ import annotations

import glob
import math
import os
import statistics

import pandas as pd

from studentprognose.data.programme_names import load_programme_names, programme_label
from studentprognose.models.cwf import LABEL_GREEN, LABEL_ORANGE, LABEL_RED, CWFParams
from studentprognose.utils.constants import FINAL_ACADEMIC_WEEK
from studentprognose.utils.weeks import week_sort_key

#: Kolom met de voorspelling van het CWF-model.
PREDICTION_COL = "Prognose_cwf"
_MAPE_COL = "MAPE_Prognose_cwf"
_ACTUAL_COL = "Aantal_studenten"

#: Interval- en labelkolommen van het CWF-model.
_CWF_LOWER = "cwf_ondergrens"
_CWF_UPPER = "cwf_bovengrens"
_CWF_LABEL = "cwf_betrouwbaarheid"
_CWF_FILL = "cwf_vulgraad"
_CWF_RATIO = "cwf_ratiofactor"
_CWF_WEIGHT = "cwf_gewicht"  # ontbreekt in uitvoer van vóór deze kolom

#: Soort outputbestand → naam in de keuzelijst.
_FILE_LABELS = {
    "first-years": "Eerstejaars",
    "higher-years": "Hogerejaars",
    "volume": "Eerstejaars en hogerejaars samen",
}

#: Grenzen (fractie) voor de kleur van een MAPE-waarde: groen / oranje / rood.
MAPE_GOOD_MAX = 0.10
MAPE_MEDIUM_MAX = 0.25

PROGRAMME_COL = "Croho groepeernaam"
#: Leesbare naam naast de sleutel in de uitvoer (#326); ontbreekt in oudere uitvoer.
PROGRAMME_NAME_COL = "Opleidingsnaam"


def is_usable_output(path: str) -> bool:
    """True als ``path`` een niet-leeg bestand is.

    Oudere versies maakten outputbestanden aan het begin van een run leeg; een
    mislukte run liet dan een bestand van 0 bytes achter (#322). Zo'n bestand is
    geen resultaat en mag de GUI niet laten denken dat er output is.
    """
    try:
        return os.path.getsize(path) > 0
    except OSError:
        return False


def find_output_files(output_dir: str) -> list[tuple[str, str]]:
    """Zoek de definitieve uitvoer van het CWF-model (geen prelim/totaal).

    Returns:
        Lijst van ``(leesbare naam, pad)``, nieuwste eerst.
    """
    results: list[tuple[str, str]] = []
    for path in glob.glob(os.path.join(output_dir, "output_*_cwf.xlsx")):
        kind = os.path.basename(path)[len("output_") : -len("_cwf.xlsx")]
        if kind.startswith("prelim") or not is_usable_output(path):
            continue
        results.append((_FILE_LABELS.get(kind, kind), path))
    results.sort(key=lambda t: os.path.getmtime(t[1]), reverse=True)
    return results


def load_output(path: str) -> pd.DataFrame:
    """Laad een outputbestand (expliciete engine voor .xlsx)."""
    return pd.read_excel(path, engine="openpyxl")


def prediction_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Alleen de rijen met een voorspelling (de voorspelweek of -weken).

    Heeft geen enkele rij een voorspelling, dan de rijen van de kleinste week.
    """
    if PREDICTION_COL in df.columns and df[PREDICTION_COL].notna().any():
        return df[df[PREDICTION_COL].notna()].copy()
    if "Weeknummer" in df.columns and df["Weeknummer"].notna().any():
        return df[df["Weeknummer"] == int(df["Weeknummer"].min())].copy()
    return df.copy()


def prediction_moments(
    df: pd.DataFrame, final_week: int = FINAL_ACADEMIC_WEEK
) -> dict[int, list[int]]:
    """De voorspelde jaren met per jaar de voorspelweken (#355).

    Args:
        df: Het volledige outputframe.
        final_week: Laatste week van het academisch jaar.

    Returns:
        ``{jaar: [weken]}``: jaren oplopend, weken in academische volgorde (week
        40 komt dus vóór week 6). Het laatste jaar met de laatste week is de
        meest recente voorspelling. Leeg als jaar of week in de output ontbreekt.
    """
    if not {"Collegejaar", "Weeknummer"} <= set(df.columns):
        return {}
    pairs = prediction_rows(df)[["Collegejaar", "Weeknummer"]].dropna().astype(int)
    return {
        int(year): sorted(
            (int(w) for w in group["Weeknummer"].unique()),
            key=lambda w: week_sort_key(w, final_week),
        )
        for year, group in pairs.groupby("Collegejaar")
    }


def select_moment(df: pd.DataFrame, year: int, week: int) -> pd.DataFrame:
    """Alleen de rijen van één voorspeld jaar en één voorspelweek."""
    return df[(df["Collegejaar"] == year) & (df["Weeknummer"] == week)].copy()


def count_without_prediction(df: pd.DataFrame) -> int:
    """Aantal rijen zonder voorspelling, voor een frame van één voorspelmoment."""
    if PREDICTION_COL not in df.columns or df[PREDICTION_COL].isna().all():
        return 0
    return int(df[PREDICTION_COL].isna().sum())


def error_share(rows: list[dict], key: str = "voorspelling") -> float | None:
    """Hoe ver een voorspelling ernaast zat, als deel van alle studenten samen.

    Alle afwijkingen opgeteld, gedeeld door de werkelijke instroom. Grote opleidingen
    tellen zo zwaarder mee dan kleine, waar één student al een groot percentage is.

    Args:
        rows: Rijen uit :func:`programme_rows`.
        key: Veld met de voorspelling: ``voorspelling`` of ``vorig_jaar``.

    Returns:
        Fractie, bijvoorbeeld ``0.15``. Alleen rijen waarvan de werkelijke instroom,
        de voorspelling én de instroom van vorig jaar bekend zijn tellen mee, zodat
        twee voorspellingen over dezelfde opleidingen gaan. Anders ``None``.
    """
    known = [
        r
        for r in rows
        if None not in (r.get("werkelijk"), r.get("voorspelling"), r.get("vorig_jaar"))
    ]
    total = sum(r["werkelijk"] for r in known)
    if not total:
        return None
    return sum(abs(r[key] - r["werkelijk"]) for r in known) / total


def what_if(row: dict, change: float) -> float | None:
    """Prognose als er meer of minder aanmeldingen waren geweest.

    De prognose is ``gewicht × aanmeldingen × ratio + (1 − gewicht) × eerdere instroom``.
    Bij andere aanmeldingen verandert dus alleen het eerste deel.

    Args:
        row: Rij uit :func:`programme_rows`.
        change: Verandering als fractie: ``0.1`` is 10% meer aanmeldingen.

    Returns:
        De nieuwe prognose, of ``None`` als de uitvoer de nodige kolommen mist.
    """
    parts = [row.get(k) for k in ("voorspelling", "gewicht", "ratio", "pijplijn")]
    if None in parts:
        return None
    prediction, weight, ratio, pipeline = parts
    return max(0.0, prediction + weight * ratio * pipeline * change)


def mape_bucket(mape: float | None) -> str:
    """Kleurbucket voor een MAPE-waarde (fractie): groen/oranje/rood.

    Returns:
        ``"positive"`` (<0.10), ``"warning"`` (<0.25) of ``"negative"`` (≥0.25).
        ``"grey"`` bij ontbrekende waarde.
    """
    if mape is None or (isinstance(mape, float) and pd.isna(mape)):
        return "grey"
    if mape < MAPE_GOOD_MAX:
        return "positive"
    if mape < MAPE_MEDIUM_MAX:
        return "warning"
    return "negative"


def programme_rows(
    df: pd.DataFrame, previous: dict[tuple, float] | None = None
) -> list[dict]:
    """Bouw de rijen voor het overzicht, gesorteerd op absolute afwijking.

    Args:
        df: Uitvoer van het CWF-model.
        previous: Werkelijke instroom per ``(jaar, opleiding, herkomst, examentype)``,
            zie :func:`gui.project_results.known_intake`. Vult ``vorig_jaar``.

    Returns:
        Per opleiding × herkomst × examentype een dict met een unieke ``id``, de
        voorspelling met marge en label, de werkelijke instroom en de afwijking. Een
        waarde die in de uitvoer ontbreekt is ``None``.
    """
    rows = prediction_rows(df)
    labels = programme_labels(rows)
    records: list[dict] = []

    for _, r in rows.iterrows():
        prediction = _safe_float(r.get(PREDICTION_COL))
        actual = _safe_float(r.get(_ACTUAL_COL))
        deviation = (
            abs(prediction - actual)
            if prediction is not None and actual is not None
            else None
        )
        mape = _safe_float(r.get(_MAPE_COL))
        label = r.get(_CWF_LABEL)
        year, week = _safe_int(r.get("Collegejaar")), _safe_int(r.get("Weeknummer"))
        programme = str(r.get(PROGRAMME_COL, ""))
        origin, exam = str(r.get("Herkomst", "")), str(r.get("Examentype", ""))
        enrolled = _safe_float(r.get("Inschrijvingen")) or 0.0
        weighted = _safe_float(r.get("Gewogen vooraanmelders"))
        unweighted = _safe_float(r.get("Ongewogen vooraanmelders"))
        records.append(
            {
                "id": "|".join(str(part) for part in (programme, origin, exam, year, week)),
                "jaar": year,
                "week": week,
                "opleiding": programme,
                "naam": labels.get(programme, programme),
                "herkomst": origin,
                "examentype": exam,
                "voorspelling": None if prediction is None else round(prediction, 1),
                "ondergrens": _safe_float(r.get(_CWF_LOWER)),
                "bovengrens": _safe_float(r.get(_CWF_UPPER)),
                "vulgraad": _safe_float(r.get(_CWF_FILL)),
                "betrouwbaarheid": None if pd.isna(label) else str(label),
                "ratio": _safe_float(r.get(_CWF_RATIO)),
                "gewicht": _safe_float(r.get(_CWF_WEIGHT)),
                "pijplijn": None if weighted is None else weighted + enrolled,
                "aanmeldingen": None if unweighted is None else unweighted + enrolled,
                "werkelijk": None if actual is None else round(actual, 1),
                "afwijking": None if deviation is None else round(deviation, 1),
                "mape": None if mape is None else round(mape, 3),
                "kleur": mape_bucket(mape),
                "vorig_jaar": (previous or {}).get(
                    ((year or 0) - 1, programme, origin, exam)
                ),
            }
        )

    # Zonder bekende instroom is er geen afwijking: dan de grootste opleidingen eerst.
    records.sort(
        key=lambda d: (d["afwijking"] is None, -(d["afwijking"] or 0), -(d["voorspelling"] or 0))
    )
    return records


def filter_records(
    records: list[dict],
    *,
    search: str = "",
    herkomst: str | None = None,
    examentype: str | None = None,
    betrouwbaarheid: str | None = None,
) -> list[dict]:
    """Filter tabelrijen op zoektekst en keuzes; een lege keuze filtert niet.

    Args:
        records: Rijen uit :func:`programme_rows`.
        search: Zoektekst in naam en code. Alle woorden moeten voorkomen,
            ongeacht de volgorde of hoofdletters.
        herkomst: Alleen deze herkomst.
        examentype: Alleen dit examentype.
        betrouwbaarheid: Alleen dit CWF-label.
    """
    words = (search or "").lower().split()
    choices = {
        "herkomst": herkomst,
        "examentype": examentype,
        "betrouwbaarheid": betrouwbaarheid,
    }
    return [
        r
        for r in records
        if all(not wanted or r.get(key) == wanted for key, wanted in choices.items())
        and all(word in f"{r['naam']} {r['opleiding']}".lower() for word in words)
    ]


def totals(records: list[dict]) -> dict:
    """Tel de voorspellingen op, en de werkelijke instroom als die compleet is.

    Returns:
        ``{"voorspelling": float | None, "werkelijk": float | None}``. Het
        werkelijke totaal is ``None`` zodra het bij één rij met een voorspelling
        ontbreekt: dan zijn de twee totalen niet te vergelijken.
    """
    predicted = [r for r in records if r["voorspelling"] is not None]
    if not predicted:
        return {"voorspelling": None, "werkelijk": None}
    actuals = [r["werkelijk"] for r in predicted]
    return {
        "voorspelling": sum(r["voorspelling"] for r in predicted),
        "werkelijk": None if None in actuals else sum(actuals),
    }


def typical_margin(records: list[dict]) -> float | None:
    """Breedte van het interval bij een doorsnee opleiding, als deel van de prognose.

    De mediaan over de opleidingen. Een interval voor het totaal bestaat niet: de
    intervallen gelden per opleiding en zijn niet op te tellen.

    Returns:
        Bijv. ``0.5`` als het interval half zo breed is als de prognose, of ``None``
        zonder intervallen.
    """
    widths = [
        (r["bovengrens"] - r["ondergrens"]) / r["voorspelling"]
        for r in records
        if r["voorspelling"]
        and r.get("ondergrens") is not None
        and r.get("bovengrens") is not None
    ]
    return statistics.median(widths) if widths else None


def format_count(value: float | None) -> str:
    """Rond af op hele studenten, met een punt voor duizendtallen."""
    return "—" if value is None else f"{value:,.0f}".replace(",", ".")


def format_percentage(fraction: float, decimals: int = 0) -> str:
    """Schrijf een fractie als percentage, met een decimale komma."""
    return f"{fraction * 100:.{decimals}f}%".replace(".", ",")


def label_legend(params: CWFParams) -> list[tuple[str, str]]:
    """``(label, betekenis)`` per betrouwbaarheidslabel, met de ingestelde grenzen."""
    return [
        (
            LABEL_GREEN,
            "Zeer waarschijnlijk solide. Minstens "
            f"{format_percentage(params.reliability_green_min_fill)} van de "
            "aanmeldingen is naar verwachting binnen en het model zat er in eerdere "
            "jaren op dit moment steeds dichtbij.",
        ),
        (LABEL_ORANGE, "Bruikbare indicatie. Plan met het interval, niet met één getal."),
        (
            LABEL_RED,
            "Alleen een indicatie. Het is nog vroeg (minder dan "
            f"{format_percentage(params.reliability_orange_min_fill)} van de "
            "aanmeldingen binnen), er is te weinig historie, of het model zat er "
            "eerder ver naast.",
        ),
    ]


def label_explanation(row: dict, params: CWFParams) -> str | None:
    """Leg uit waarom een rij dit label heeft, voor zover de uitvoer dat laat zien.

    De uitvoer bevat de vulgraad, maar niet de fouten uit eerdere jaren. Is de
    vulgraad niet de oorzaak, dan noemt de tekst daarom de overgebleven redenen.
    Bij Rood verwijst de tekst niet naar eerdere jaren als bron van de vulgraad:
    zonder historie rekent het model die uit het lopende jaar zelf.

    Args:
        row: Tabelrij uit :func:`programme_rows`.
        params: De CWF-parameters van het project (voor de grenzen).

    Returns:
        De toelichting, of ``None`` als de rij geen label heeft.
    """
    label, fill = row.get("betrouwbaarheid"), row.get("vulgraad")
    if not label:
        return None
    seen = (
        f"In eerdere jaren was op dit moment gemiddeld {format_percentage(fill, 1)} "
        "van de aanmeldingen binnen"
        if fill is not None
        else None
    )
    if label == LABEL_GREEN:
        reason = "het model zat er toen steeds dichtbij"
        return f"{seen}, en {reason}." if seen else f"{reason.capitalize()}."
    if label == LABEL_RED:
        if row.get("voorspelling") == 0:
            return "Het model voorspelt hier 0 studenten. Dan is het label altijd Rood."
        if fill is not None and fill < params.reliability_orange_min_fill:
            return (
                f"Naar schatting is nu {format_percentage(fill, 1)} van de "
                "aanmeldingen binnen. Dat is minder dan "
                f"{format_percentage(params.reliability_orange_min_fill)}: te vroeg "
                "voor een betrouwbare voorspelling."
            )
        return (
            f"Er zijn minder dan {params.reliability_min_own_years} eerdere jaren om "
            "het model op te toetsen, of het model zat er in een eerder jaar ver naast."
        )
    if fill is not None and fill < params.reliability_green_min_fill:
        return (
            f"{seen}. Voor Groen is minstens "
            f"{format_percentage(params.reliability_green_min_fill)} nodig."
        )
    reason = "het model zat er in eerdere jaren niet steeds dicht genoeg bij voor Groen"
    return f"{seen}, maar {reason}." if seen else f"{reason.capitalize()}."


def programme_labels(df: pd.DataFrame) -> dict[str, str]:
    """``{sleutel: "naam (code)"}`` voor de opleidingen in een uitvoerframe.

    Gebruikt de kolom ``Opleidingsnaam`` uit de uitvoer; ontbreekt die (oudere
    uitvoer), dan de meegeleverde DUO-tabel. De sleutel blijft de code.
    """
    if PROGRAMME_COL not in df.columns:
        return {}
    keys = df[PROGRAMME_COL].dropna().astype(str).unique()
    if PROGRAMME_NAME_COL in df.columns:
        pairs = df[[PROGRAMME_COL, PROGRAMME_NAME_COL]].dropna().drop_duplicates(PROGRAMME_COL)
        names = {}
        for key, name in zip(pairs[PROGRAMME_COL].astype(str), pairs[PROGRAMME_NAME_COL]):
            if key.isdigit() and str(name) != key:
                names[int(key)] = str(name)
    else:
        names = load_programme_names()
    return {k: programme_label(k, names) for k in keys}


def _safe_float(value) -> float | None:
    """Getal, of ``None`` bij een ontbrekende of oneindige waarde.

    De MAPE is oneindig bij een werkelijke instroom van 0. NiceGUI kan NaN en
    oneindig niet naar de browser sturen.
    """
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _safe_int(value) -> int | None:
    number = _safe_float(value)
    return None if number is None else int(number)


#: Dashboards die het pakket bij een run maakt (zie output/dashboard.py).
_DASHBOARDS = [
    ("Per opleiding", "cwf/dashboard.html"),
    ("Eindoverzicht", "final/dashboard_cwf.html"),
]


def dashboard_links(output_dir: str) -> list[tuple[str, str]]:
    """``(label, pad relatief aan visualisations/)`` van elk bestaand dashboard."""
    vis = os.path.join(output_dir, "visualisations")
    return [
        (label, rel) for label, rel in _DASHBOARDS if os.path.isfile(os.path.join(vis, rel))
    ]


def resolve_dashboard(output_dir: str, rel_path: str) -> str | None:
    """Zet een dashboardpad veilig om naar een absoluut bestandspad.

    Alleen ``.html``-bestanden binnen ``<output_dir>/visualisations`` worden
    toegestaan, zodat de route geen willekeurige bestanden kan serveren.

    Returns:
        Het absolute pad, of ``None`` als het pad ongeldig is of niet bestaat.
    """
    vis = os.path.realpath(os.path.join(output_dir, "visualisations"))
    full = os.path.realpath(os.path.join(vis, rel_path))
    if not full.startswith(vis + os.sep) or not full.endswith(".html"):
        return None
    return full if os.path.isfile(full) else None


def zip_output_dir(output_dir: str) -> bytes:
    """Pak alle uitvoer van een project in één zip (voor downloaden).

    Handig om de uitkomsten mee te nemen of door te sturen: de Excel-bestanden en
    de dashboards (``visualisations/``). Tijdelijke vergrendelbestanden van Excel
    en LibreOffice gaan niet mee; Windows laat die ook niet lezen.

    Args:
        output_dir: ``<project>/data/output``.

    Returns:
        De zip als bytes; leeg zip-archief als de map niet bestaat.
    """
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        if os.path.isdir(output_dir):
            for dirpath, _dirnames, filenames in os.walk(output_dir):
                for name in sorted(filenames):
                    full = os.path.join(dirpath, name)
                    if os.path.islink(full) or name.startswith(("~$", ".~lock.")):
                        continue
                    zf.write(full, os.path.relpath(full, output_dir))
    return buffer.getvalue()
