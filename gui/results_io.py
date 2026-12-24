"""Uitlezen en samenvatten van de voorspellingsoutput voor het resultatenoverzicht.

Pure logica (geen NiceGUI). De voorspelling is verankerd op de predict-week: de
kolom met de voorspelling (bijv. ``SARIMA_cumulative`` of ``Ensemble_prediction``)
is alleen op die week gevuld. :func:`prediction_rows` reduceert de output daarom
tot één rij per opleiding × herkomst × examentype per voorspeld jaar en week. Bij
een run met meerdere jaren of weken kiest :func:`select_moment` er één (#355).
"""

from __future__ import annotations

import glob
import os

import pandas as pd

from studentprognose.data.programme_names import load_programme_names, programme_label
from studentprognose.models.cwf import LABEL_GREEN, LABEL_ORANGE, LABEL_RED, CWFParams
from studentprognose.utils.constants import FINAL_ACADEMIC_WEEK
from studentprognose.utils.weeks import week_sort_key

#: Leesbare namen voor de voorspelkolommen in de output. Een nieuwe gebruiker
#: herkent "Ratio-model" wel, maar "Prognose_ratio" niet (#322).
MODEL_LABELS = {
    "Weighted_ensemble_prediction": "Gewogen ensemble",
    "Ensemble_prediction": "Ensemble",
    "SARIMA_cumulative": "Cumulatief (SARIMA)",
    "SARIMA_individual": "Individueel",
    "Prognose_ratio": "Ratio-model",
    "Prognose_cwf": "CWF",
}


def model_label(column: str | None) -> str:
    """Geef de leesbare naam van een voorspelkolom (de kolomnaam als hij onbekend is)."""
    if not column:
        return ""
    return MODEL_LABELS.get(column, column)


#: Voorkeursvolgorde voor de primaire voorspelkolom (eerste die bestaat wint).
_PREDICTION_COLUMNS = [
    "Weighted_ensemble_prediction",
    "Ensemble_prediction",
    "SARIMA_cumulative",
    "SARIMA_individual",
    "Prognose_cwf",
]

#: Interval- en labelkolommen van het CWF-model.
_CWF_LOWER = "cwf_ondergrens"
_CWF_UPPER = "cwf_bovengrens"
_CWF_LABEL = "cwf_betrouwbaarheid"
_CWF_FILL = "cwf_vulgraad"

#: Grenzen (fractie) voor de kleur van een MAPE-waarde: groen / oranje / rood.
MAPE_GOOD_MAX = 0.10
MAPE_MEDIUM_MAX = 0.25

#: Kolomprefixen van foutmaten die als "model" in de vergelijking meetellen.
_MAE_PREFIX = "MAE_"
_MAPE_PREFIX = "MAPE_"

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
    """Zoek de definitieve outputbestanden (geen prelim/totaal).

    Returns:
        Lijst van ``(label, pad)``, nieuwste eerst.
    """
    results: list[tuple[str, str]] = []
    for path in glob.glob(os.path.join(output_dir, "output_*.xlsx")):
        name = os.path.basename(path)
        if name.startswith("output_prelim") or "_ci_test" in name:
            continue
        if not is_usable_output(path):
            continue
        results.append((name, path))
    results.sort(key=lambda t: os.path.getmtime(t[1]), reverse=True)
    return results


def load_output(path: str) -> pd.DataFrame:
    """Laad een outputbestand (expliciete engine voor .xlsx)."""
    return pd.read_excel(path, engine="openpyxl")


def primary_prediction_column(df: pd.DataFrame) -> str | None:
    """Bepaal de primaire voorspelkolom die in ``df`` aanwezig is."""
    for col in _PREDICTION_COLUMNS:
        if col in df.columns:
            return col
    return None


def prediction_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Reduceer tot de verankerrijen (de predict-week of -weken).

    De predict-week is de week waarop de primaire voorspelkolom gevuld is. Valt
    terug op de kleinste weeknummer als er geen voorspelkolom is.
    """
    pred_col = primary_prediction_column(df)
    if pred_col is not None and df[pred_col].notna().any():
        anchored = df[df[pred_col].notna()]
        if not anchored.empty:
            return anchored.copy()
    if "Weeknummer" in df.columns and df["Weeknummer"].notna().any():
        first_week = int(df["Weeknummer"].min())
        return df[df["Weeknummer"] == first_week].copy()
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
    pred_col = primary_prediction_column(df)
    if pred_col is None or df[pred_col].isna().all():
        return 0
    return int(df[pred_col].isna().sum())


def _clean_metric(series: pd.Series) -> pd.Series:
    """Vervang inf door NaN zodat gemiddelden robuust zijn."""
    return pd.to_numeric(series, errors="coerce").replace(
        [float("inf"), float("-inf")], float("nan")
    )


def model_comparison(rows: pd.DataFrame) -> dict[str, float]:
    """Gemiddelde MAE per model (uit de ``MAE_``-kolommen).

    Returns:
        ``{modelnaam: gemiddelde_mae}`` (lege dict als er geen MAE-kolommen zijn).
    """
    result: dict[str, float] = {}
    for col in rows.columns:
        if col.startswith(_MAE_PREFIX):
            mean = _clean_metric(rows[col]).mean()
            if pd.notna(mean):
                result[col[len(_MAE_PREFIX) :]] = float(mean)
    return result


def best_model_by_mape(rows: pd.DataFrame) -> tuple[str | None, float | None]:
    """Bepaal het model met de laagste gemiddelde MAPE.

    Returns:
        ``(modelnaam, gemiddelde_mape)`` of ``(None, None)``.
    """
    best_name, best_value = None, None
    for col in rows.columns:
        if col.startswith(_MAPE_PREFIX):
            mean = _clean_metric(rows[col]).mean()
            if pd.notna(mean) and (best_value is None or mean < best_value):
                best_name, best_value = col[len(_MAPE_PREFIX) :], float(mean)
    return best_name, best_value


def compute_kpis(df: pd.DataFrame) -> dict:
    """Bereken de KPI's voor het overzicht.

    Returns:
        Dict met ``n_programmes``, ``year``, ``week``, ``best_model``,
        ``best_mape`` (fractie, of ``None``).
    """
    rows = prediction_rows(df)
    n_programmes = (
        int(rows[PROGRAMME_COL].nunique()) if PROGRAMME_COL in rows.columns else 0
    )
    year = (
        int(rows["Collegejaar"].max())
        if "Collegejaar" in rows.columns and rows["Collegejaar"].notna().any()
        else None
    )
    week = (
        int(rows["Weeknummer"].min())
        if "Weeknummer" in rows.columns and rows["Weeknummer"].notna().any()
        else None
    )
    best_model, best_mape = best_model_by_mape(rows)
    return {
        "n_programmes": n_programmes,
        "year": year,
        "week": week,
        "best_model": best_model,
        "best_mape": best_mape,
    }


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


def programme_rows(df: pd.DataFrame) -> list[dict]:
    """Bouw de tabelrijen voor het overzicht, gesorteerd op absolute afwijking.

    Elke rij bevat een unieke ``id``, opleiding, herkomst, examentype, jaar, week,
    voorspelling, werkelijk, afwijking, mape en een kleurbucket. Bij CWF-output
    ook ``ondergrens``, ``bovengrens``, ``vulgraad`` en ``betrouwbaarheid``
    (Groen/Oranje/Rood).
    """
    rows = prediction_rows(df)
    pred_col = primary_prediction_column(rows)
    mape_col = _pick_mape_for(pred_col)
    labels = programme_labels(rows)
    records: list[dict] = []

    for _, r in rows.iterrows():
        prediction = _safe_float(r.get(pred_col)) if pred_col else None
        actual = _safe_float(r.get("Aantal_studenten"))
        deviation = (
            abs(prediction - actual)
            if prediction is not None and actual is not None
            else None
        )
        mape = None
        if mape_col and mape_col in rows.columns:
            mape = _safe_float(r.get(mape_col))
        cwf = {}
        if _CWF_LABEL in rows.columns:
            label = r.get(_CWF_LABEL)
            cwf = {
                "ondergrens": _safe_float(r.get(_CWF_LOWER)),
                "bovengrens": _safe_float(r.get(_CWF_UPPER)),
                "vulgraad": _safe_float(r.get(_CWF_FILL)),
                "betrouwbaarheid": None if pd.isna(label) else str(label),
            }
        year, week = _safe_int(r.get("Collegejaar")), _safe_int(r.get("Weeknummer"))
        records.append(
            {
                **cwf,
                "id": "|".join(
                    str(part)
                    for part in (
                        r.get(PROGRAMME_COL, ""),
                        r.get("Herkomst", ""),
                        r.get("Examentype", ""),
                        year,
                        week,
                    )
                ),
                "jaar": year,
                "week": week,
                "opleiding": str(r.get(PROGRAMME_COL, "")),
                "naam": labels.get(str(r.get(PROGRAMME_COL, "")), str(r.get(PROGRAMME_COL, ""))),
                "herkomst": str(r.get("Herkomst", "")),
                "examentype": str(r.get("Examentype", "")),
                "voorspelling": round(prediction, 1)
                if prediction is not None
                else None,
                "werkelijk": round(actual, 1) if actual is not None else None,
                "afwijking": round(deviation, 1) if deviation is not None else None,
                "mape": round(mape, 3) if mape is not None else None,
                "kleur": mape_bucket(mape),
            }
        )

    records.sort(key=lambda d: (d["afwijking"] is None, -(d["afwijking"] or 0)))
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
        if fill is not None and fill < params.reliability_orange_min_fill:
            return (
                f"{seen}. Dat is minder dan "
                f"{format_percentage(params.reliability_orange_min_fill)}: te vroeg "
                "voor een betrouwbare voorspelling."
            )
        reason = (
            f"er zijn minder dan {params.reliability_min_own_years} eerdere jaren om "
            "het model op te toetsen, of het model zat er in een eerder jaar ver naast"
        )
        return f"{seen}, maar {reason}." if seen else f"{reason.capitalize()}."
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


def _pick_mape_for(pred_col: str | None) -> str | None:
    """Kies de MAPE-kolom die bij de primaire voorspelkolom hoort."""
    if pred_col is None:
        return None
    candidate = f"{_MAPE_PREFIX}{pred_col}"
    return candidate


def audit_diff(totaal: pd.DataFrame, *, shift_threshold: float = 0.10) -> dict:
    """Vergelijk de twee laatste runs in het ``_totaal``-auditbestand.

    Args:
        totaal: Het audittrail-DataFrame (bevat een ``Run_date``-kolom).
        shift_threshold: Relatieve verschuiving vanaf waar een opleiding als
            "grote verschuiving" telt (default 10%).

    Returns:
        Dict met ``available`` (bool), en bij True: ``new_programmes`` (lijst) en
        ``shifts`` (lijst van dicts met opleiding, oud, nieuw, verschil-fractie).
    """
    if "Run_date" not in totaal.columns:
        return {"available": False}
    dates = sorted(totaal["Run_date"].dropna().unique())
    if len(dates) < 2:
        return {"available": False}

    prev, curr = dates[-2], dates[-1]
    pred_col = primary_prediction_column(totaal)
    if pred_col is None:
        return {"available": False}

    key_cols = [PROGRAMME_COL, "Herkomst", "Examentype"]
    key_cols = [c for c in key_cols if c in totaal.columns]

    def _anchor(date):
        sub = totaal[(totaal["Run_date"] == date) & (totaal[pred_col].notna())]
        return sub.set_index(key_cols)[pred_col]

    prev_s, curr_s = _anchor(prev), _anchor(curr)
    labels = programme_labels(totaal)

    def _key_str(idx) -> str:
        parts = idx if isinstance(idx, tuple) else (idx,)
        return " · ".join(
            labels.get(str(x), str(x)) if i == 0 else str(x) for i, x in enumerate(parts)
        )

    new_keys = set(map(_key_str, curr_s.index)) - set(map(_key_str, prev_s.index))
    shifts = []
    for idx, new_val in curr_s.items():
        if idx in prev_s.index:
            old_val = prev_s.loc[idx]
            old_scalar = _safe_float(
                old_val.iloc[0] if hasattr(old_val, "iloc") else old_val
            )
            new_scalar = _safe_float(
                new_val.iloc[0] if hasattr(new_val, "iloc") else new_val
            )
            if old_scalar and new_scalar and old_scalar != 0:
                rel = (new_scalar - old_scalar) / abs(old_scalar)
                if abs(rel) >= shift_threshold:
                    shifts.append(
                        {
                            "opleiding": _key_str(idx),
                            "oud": round(old_scalar, 1),
                            "nieuw": round(new_scalar, 1),
                            "verschil": round(rel, 3),
                        }
                    )
    shifts.sort(key=lambda d: -abs(d["verschil"]))
    return {
        "available": True,
        "new_programmes": sorted(new_keys),
        "shifts": shifts,
    }


def _key_str(idx) -> str:
    if isinstance(idx, tuple):
        return " · ".join(str(x) for x in idx)
    return str(idx)


def _safe_float(value) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(f):
        return None
    return f


def _safe_int(value) -> int | None:
    number = _safe_float(value)
    return None if number is None else int(number)


#: Outputsuffix → dashboardpagina's van de modelsporen (zie output/dashboard.py).
_DASHBOARD_TRACKS = {
    "cumulatief": [("cumulative", "Cumulatief")],
    "individueel": [("individual", "Individueel")],
    "beide": [("individual", "Individueel"), ("cumulative", "Cumulatief")],
    "cwf": [("cwf", "CWF")],
}


def dashboard_links(output_dir: str, output_filename: str) -> list[tuple[str, str]]:
    """Vind de interactieve dashboards die bij een outputbestand horen.

    Args:
        output_dir: De ``data/output``-map van het project.
        output_filename: Naam van het outputbestand, bijv.
            ``output_first-years_cwf.xlsx``.

    Returns:
        ``(label, pad relatief aan visualisations/)`` voor elk bestaand
        dashboard; leeg als er (nog) geen dashboards zijn gegenereerd.
    """
    stem = os.path.splitext(output_filename)[0]
    suffix = stem.rsplit("_", 1)[-1]
    tracks = _DASHBOARD_TRACKS.get(suffix)
    if tracks is None:
        return []
    vis = os.path.join(output_dir, "visualisations")
    candidates = [(label, f"{track}/dashboard.html") for track, label in tracks]
    candidates.append(("Eindoverzicht", f"final/dashboard_{suffix}.html"))
    return [
        (label, rel)
        for label, rel in candidates
        if os.path.isfile(os.path.join(vis, rel))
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
