"""Eén A4 per opleiding, om af te drukken of als pdf te bewaren.

De pagina heeft geen menu en past op één vel. De knop opent het afdrukvenster van de
browser; daar kies je ook *Bewaren als pdf*.
"""

from __future__ import annotations

import datetime
import logging
import os

from nicegui import run, ui

from gui import applicant_curve, project_results, results_io, theme
from gui.components import charts, style
from gui.components.states import empty_state
from gui.state import STATE

logger = logging.getLogger(__name__)

_CSS = f"""
body {{ background: {theme.SURFACE}; }}
.sp-a4 {{ width: 210mm; max-width: 100%; min-height: 296mm; margin: 24px auto; background: #fff; padding: 14mm 15mm;
  display: flex; flex-direction: column; gap: 5mm; box-sizing: border-box; }}
.sp-a4-top {{ background: {theme.NPULS_PINK}; border-radius: 18px; padding: 8mm; }}
.sp-a4 h1 {{ font-size: 26px; line-height: 1.2; font-weight: 700; letter-spacing: -.02em; margin: 0; }}
.sp-a4 h2 {{ font-size: 15px; line-height: 1.3; font-weight: 700; margin: 0 0 2mm; }}
.sp-a4 table {{ border-collapse: collapse; font-size: 13px; }}
.sp-a4 td, .sp-a4 th {{ padding: 4px 18px 4px 0; text-align: right; font-variant-numeric: tabular-nums; }}
.sp-a4 td:first-child, .sp-a4 th:first-child {{ text-align: left; }}
.sp-a4 tr + tr {{ border-top: 1px solid {theme.LINE}; }}
.sp-a4-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8mm; }}
@page {{ size: A4; margin: 0; }}
@media print {{
  body {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  .nicegui-content {{ padding: 0 !important; }}
  .sp-a4 {{ margin: 0; width: 210mm; height: 296mm; overflow: hidden; }}
  .nicegui-content, .q-page, .q-page-container, .q-layout {{ min-height: 0 !important; display: block !important; }}
  #popup, .q-notifications {{ display: none !important; }}
}}
@media (max-width: 700px) {{ .sp-a4 {{ padding: 20px; }} .sp-a4-row {{ grid-template-columns: 1fr; }} }}
"""


def create() -> None:
    """Registreer de route ``/a4``."""

    @ui.page("/a4", response_timeout=60)
    async def sheet_page(bestand: str = "", id: str = "") -> None:  # noqa: A002 — naam in de URL
        style.apply()
        ui.add_css(_CSS)
        ui.page_title("Opleiding op één A4 · Studentprognose")
        # Alleen uitvoer van het open project; de naam uit de URL is nooit een pad.
        files = {
            os.path.basename(path): path
            for _label, path in results_io.find_output_files(STATE.output_dir or "")
        }
        found = None
        if bestand in files:
            try:
                results = await run.io_bound(project_results.load, files[bestand])
                found = _find(results, id)
            except Exception:  # noqa: BLE001 — kapot bestand: toon de uitleg hieronder
                logger.exception("Uitvoer niet te lezen voor het A4")
        if found is None:
            empty_state(
                icon="description",
                title="Deze opleiding is niet gevonden",
                message="Misschien heb je intussen een ander project geopend of opnieuw voorspeld.",
                action_label="Naar Resultaten",
                on_action=lambda: ui.navigate.to("/output"),
            )
            return
        row, weeks, points = found
        curve = None
        try:
            curve = await run.io_bound(
                applicant_curve.curve_for_output, os.path.dirname(files[bestand]), results.config, row
            )
        except Exception:  # noqa: BLE001 — het verloop is een extra
            logger.exception("Aanmeldverloop niet te laden voor het A4")
        ui.page_title(f"{row['naam']} · {row['jaar']} week {row['week']}")
        _render(row, weeks, points, curve, results)


def _find(
    results: project_results.ProjectResults, row_id: str
) -> tuple[dict, list[int], list[dict]] | None:
    """Zoek een opleiding, met de prognose van alle weken van dat jaar."""
    programme, _, rest = row_id.partition("|")
    parts = rest.split("|")
    if len(parts) != 4 or not (parts[2].isdigit() and parts[3].isdigit()):
        return None
    origin, exam, year = parts[0], parts[1], int(parts[2])
    weeks, points, chosen = [], [], None
    for week in results.moments.get(year, []):
        for row in results.rows(year, week):
            if (row["opleiding"], row["herkomst"], row["examentype"]) == (programme, origin, exam):
                if row["voorspelling"] is not None:
                    weeks.append(week)
                    points.append(row)
                if row["id"] == row_id:
                    chosen = row
    return None if chosen is None else (chosen, weeks, points)


def _render(
    row: dict,
    weeks: list[int],
    points: list[dict],
    curve: applicant_curve.ApplicantCurve | None,
    results: project_results.ProjectResults,
) -> None:
    count = results_io.format_count
    with ui.row().classes("sp-no-print w-full justify-center gap-3 pt-4"):
        ui.button(
            "Afdrukken of bewaren als pdf",
            icon="print",
            on_click=lambda: ui.run_javascript("window.print()"),
        ).props("unelevated")
    with ui.element("main").classes("sp-a4"):
        with ui.element("div").classes("sp-a4-top"):
            with ui.row().classes("w-full items-start justify-between no-wrap gap-6"):
                with ui.column().classes("gap-1"):
                    ui.label(row["naam"]).props("role=heading aria-level=1").style(
                        "font-size:26px; line-height:1.2; font-weight:700; letter-spacing:-.02em"
                    )
                    ui.label(
                        f"{row['herkomst']} · {row['examentype']} · collegejaar {row['jaar']}, "
                        f"voorspeld in week {row['week']}"
                    ).classes("text-sm")
                ui.image("/gui-assets/npuls-logo.svg").classes("w-24 flex-none").props(
                    'alt="Npuls" fit=contain no-spinner'
                )
            with ui.row().classes("items-end gap-x-12 gap-y-3 mt-6"):
                _number("Prognose", count(row["voorspelling"]), big=True)
                if row["ondergrens"] is not None:
                    _number("Marge", f"{count(row['ondergrens'])}–{count(row['bovengrens'])}")
                if row["vorig_jaar"] is not None:
                    _number("Vorig jaar", count(row["vorig_jaar"]))
                if row["werkelijk"] is not None:
                    _number("Werkelijk", count(row["werkelijk"]))
        with ui.row().classes("items-start gap-4 no-wrap"):
            if row["betrouwbaarheid"] in theme.LABEL_COLORS:
                ui.html(style.pill_html(row["betrouwbaarheid"]))
            ui.label(results_io.label_explanation(row, results.params) or "").classes("text-sm")
        if len(weeks) > 1:
            with ui.column().classes("w-full gap-0"):
                _heading("Prognose en marge per week")
                ui.echart(
                    _still(charts.season(weeks, points, weeks.index(row["week"]))), renderer="svg"
                ).classes("w-full").style("height:58mm")
        if curve is not None:
            with ui.column().classes("w-full gap-0"):
                _heading("Aanmeldingen per week, vergeleken met eerdere jaren")
                ui.echart(
                    _still(charts.applicants(curve, row["jaar"], row["week"])), renderer="svg"
                ).classes("w-full").style("height:58mm")
        with ui.element("div").classes("sp-a4-row"):
            history = sorted(
                (year, n)
                for (year, *key), n in results.intake.items()
                if tuple(key) == (row["opleiding"], row["herkomst"], row["examentype"])
                and year < row["jaar"]
            )
            with ui.column().classes("gap-0"):
                _heading("Instroom in eerdere jaren")
                cells = "".join(f"<tr><td>{y}</td><td>{count(n)}</td></tr>" for y, n in history)
                ui.html(
                    f"<table>{cells}</table>" if cells else "Er zijn geen eerdere jaren bekend."
                )
            with ui.column().classes("gap-0"):
                _heading("Zo lees je dit")
                level = results_io.format_percentage(results.params.confidence_level)
                ui.label(
                    f"Plan met de marge, niet met één getal. Het model is zo ingesteld dat de "
                    f"werkelijke instroom in {level} van de gevallen binnen de marge valt. "
                    "Het weet niets van een nieuwe campagne, een open dag of een wijziging in "
                    "de selectie. Weeg dat zelf mee."
                ).classes("text-sm")
        source = "Demo met voorbeelddata. " if STATE.is_demo else ""
        ui.label(
            f"{source}Gemaakt met Studentprognose van CEDA/Npuls op "
            f"{datetime.date.today():%d-%m-%Y}."
        ).classes("text-xs mt-auto").style(f"color:{theme.MUTED}")


def _still(options: dict) -> dict:
    """Zonder beweging: het afdrukvenster maakt meteen een foto van de pagina."""
    return {**options, "animation": False}


def _heading(text: str) -> None:
    ui.label(text).classes("text-base font-bold").props("role=heading aria-level=2")


def _number(label: str, value: str, *, big: bool = False) -> None:
    with ui.column().classes("gap-0"):
        ui.label(label).classes("text-sm")
        ui.label(value).classes("sp-num font-bold").style(
            f"font-size:{60 if big else 26}px; line-height:1.1"
        )
