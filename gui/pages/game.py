"""Versla het model: raad de instroom en vergelijk je met het model en de werkelijkheid."""

from __future__ import annotations

import logging
import random

from nicegui import run, ui

from gui import game, nav, project_results, results_io, theme
from gui.components.layout import page_shell
from gui.components.states import empty_state, section_title
from gui.state import STATE

logger = logging.getLogger(__name__)

_CSS = f"""
.sp-g {{ display: grid; width: 100%; grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr) 150px;
  gap: 8px 24px; align-items: center; padding: 16px 0; border-top: 1px solid {theme.LINE}; }}
.sp-g:first-child {{ border-top: 0; }}
.sp-g.is-out {{ grid-template-columns: minmax(0, 1fr) minmax(0, 1.4fr) 118px; }}
.sp-g-line {{ position: relative; height: 62px; }}
.sp-g-line::before {{ content: ''; position: absolute; left: 0; right: 0; top: 30px; height: 4px;
  border-radius: 2px; background: {theme.SURFACE}; }}
.sp-g-dot {{ position: absolute; top: 23px; width: 18px; height: 18px; margin-left: -9px; border-radius: 50%;
  border: 3px solid #fff; animation: sp-g-in .6s ease-out backwards; }}
.sp-g-dot.actual {{ border-radius: 3px; transform: rotate(45deg); background: {theme.ACTUAL}; animation-delay: .9s; }}
.sp-g-dot.you {{ background: {theme.NPULS_YELLOW}; box-shadow: 0 0 0 2px {theme.INK}; }}
.sp-g-dot.model {{ background: {theme.PRIMARY}; animation-delay: .4s; }}
.sp-g-tag {{ position: absolute; font-size: 12px; white-space: nowrap; transform: translateX(-50%); }}
@keyframes sp-g-in {{ from {{ opacity: 0; scale: .2; }} }}
.sp-win {{ display: inline-flex; align-items: center; justify-content: center; border-radius: 999px;
  padding: 4px 12px; font-size: 13px; font-weight: 700; color: {theme.INK}; justify-self: end; }}
.sp-win.jij {{ background: {theme.NPULS_YELLOW}; }}
.sp-win.model {{ background: {theme.TINT_BLUE}; }}
.sp-win.gelijk {{ background: {theme.SURFACE}; }}
@media (max-width: 699px) {{
  .sp-g, .sp-g.is-out {{ grid-template-columns: minmax(0, 1fr); }}
  .sp-win {{ justify-self: start; }}
}}
"""


def create() -> None:
    """Registreer de route ``/spel``."""
    nav.register_route("/spel")

    @ui.page("/spel", response_timeout=60)
    async def game_page() -> None:
        ui.add_css(_CSS)
        with page_shell(active="/spel", title="Versla het model"):
            section_title(
                "Versla het model",
                "Schat hoeveel studenten er beginnen. Zit jij dichterbij dan het model?",
            )
            if not STATE.is_initialised:
                empty_state(
                    icon="sports_esports",
                    title="Eerst een voorspelling nodig",
                    message="Start de demo op de startpagina. Daarna kun je meteen spelen.",
                    action_label="Naar de startpagina",
                    on_action=lambda: ui.navigate.to("/"),
                )
                return
            files = results_io.find_output_files(STATE.output_dir or "")
            try:
                results = (
                    await run.io_bound(project_results.load, files[0][1]) if files else None
                )
            except Exception:  # noqa: BLE001 — een kapot bestand is geen reden voor een kapotte pagina
                logger.exception("Uitvoer niet te lezen voor het spel")
                results = None
            view = _find_round(results) if results else None
            if view is None:
                empty_state(
                    icon="sports_esports",
                    title="Nog niets om te raden",
                    message=(
                        "Voor dit spel is een voorspelling nodig van een jaar waarvan de "
                        "werkelijke instroom al bekend is. Kies bij Uitvoeren een afgerond "
                        "jaar, of start de demo."
                    ),
                    action_label="Naar Uitvoeren",
                    on_action=lambda: ui.navigate.to("/run"),
                )
                return
            _GameView(*view)


def _find_round(results: project_results.ProjectResults) -> tuple[int, int, list[dict]] | None:
    """Het laatste jaar met genoeg bekende uitkomsten, met een vroege week."""
    for year in sorted(results.moments, reverse=True):
        week = game.starting_week(results.moments[year])
        rows = game.playable(results.rows(year, week))
        if len(rows) >= 2:
            return year, week, rows
    return None


class _GameView:
    """Eén ronde: raden, onthullen, opnieuw."""

    def __init__(self, year: int, week: int, rows: list[dict]) -> None:
        self._year, self._week, self._rows = year, week, rows
        self._used: set[str] = set()
        self._rng = random.Random()
        self._wins = {"jij": 0, "model": 0}
        self._area = ui.column().classes("w-full gap-4")
        self._new_round()

    def _new_round(self) -> None:
        self._round = game.draw(self._rows, self._used, self._rng)
        self._used |= {r["id"] for r in self._round}
        self._area.clear()
        with self._area:
            with ui.row().classes("w-full items-center gap-4 no-wrap px-5 py-4").style(
                f"background:{theme.TINT_YELLOW}; border-radius:18px"
            ):
                ui.icon("calendar_month").classes("sp-tile").style(
                    f"background:{theme.NPULS_YELLOW}; color:{theme.PRIMARY}"
                )
                ui.label(
                    f"Het is week {self._week} van {self._year}. Je kent de aanmeldingen tot "
                    "nu toe en weet hoeveel studenten er vorig jaar begonnen. Meer weet het "
                    "model ook niet over dit jaar."
                ).classes("text-sm")
            self._inputs: list[ui.number] = []
            with ui.card().classes("w-full gap-0"):
                for row in self._round:
                    with ui.element("div").classes("sp-g"):
                        self._title(row)
                        with ui.column().classes("gap-0 text-sm"):
                            ui.label(
                                f"Nu aangemeld: {results_io.format_count(row['aanmeldingen'])}"
                            )
                            ui.label(
                                f"Vorig jaar begonnen: {results_io.format_count(row['vorig_jaar'])}"
                            )
                        self._inputs.append(
                            ui.number("Jouw schatting", min=0, max=99999, precision=0)
                            .props("outlined dense")
                            .classes("w-full")
                            .on("keydown.enter", self._reveal)
                        )
            self._error = ui.label("").classes("sp-error").props("role=alert")
            self._error.set_visibility(False)
            ui.button("Kijk wie er wint", icon="emoji_events", on_click=self._reveal).props(
                "unelevated size=16px"
            )

    @staticmethod
    def _title(row: dict) -> None:
        with ui.column().classes("gap-0 min-w-0"):
            ui.label(row["naam"]).classes("font-semibold")
            ui.label(f"{row['herkomst']} · {row['examentype']}").classes("text-sm").style(
                f"color:{theme.MUTED}"
            )

    def _reveal(self) -> None:
        guesses = [field.value for field in self._inputs]
        if any(g is None or g < 0 for g in guesses):
            self._error.set_text("Vul bij elke opleiding een schatting in.")
            self._error.set_visibility(True)
            return
        result = game.score(guesses, self._round)
        for who in self._wins:
            self._wins[who] += result[who]
        self._area.clear()
        with self._area:
            self._render_score(result)
            with ui.card().classes("w-full gap-0"):
                for guess, row in zip(guesses, self._round, strict=True):
                    with ui.element("div").classes("sp-g is-out"):
                        self._title(row)
                        ui.html(_line_html(guess, row)).classes("w-full")
                        who = game.winner(guess, row)
                        text = {"jij": "jij wint", "model": "model wint", "gelijk": "gelijk"}[who]
                        ui.html(f'<span class="sp-win {who}">{text}</span>')
            with ui.row().classes("gap-3 items-center"):
                ui.button("Nog een ronde", icon="replay", on_click=self._new_round).props(
                    "unelevated size=16px"
                )
                ui.button(
                    "Bekijk alle resultaten", on_click=lambda: ui.navigate.to("/output")
                ).props("flat color=dark")

    def _render_score(self, result: dict) -> None:
        won = result["jij"] > result["model"]
        with ui.element("section").classes("w-full p-8").style(
            f"background:{theme.NPULS_YELLOW if won else theme.TINT_BLUE}; border-radius:28px"
        ).props("role=status"):
            ui.label(game.closing_line(result)).classes("text-3xl font-bold").style(
                "letter-spacing:-.02em"
            )
            with ui.row().classes("gap-x-12 gap-y-3 mt-4"):
                for name, key in (("Jij", "jij"), ("Model", "model")):
                    with ui.column().classes("gap-0"):
                        ui.label(name).classes("font-semibold")
                        ui.label(str(result[key])).classes("sp-num font-bold").style(
                            "font-size:64px; line-height:1.05"
                        )
                        off = results_io.format_count(result[f"{key}_ernaast"])
                        ui.label(f"samen {off} studenten ernaast").classes("text-sm")
            if self._wins != {"jij": result["jij"], "model": result["model"]}:
                ui.label(
                    f"Stand over alle rondes: jij {self._wins['jij']}, model {self._wins['model']}."
                ).classes("text-sm mt-4")


def _line_html(guess: float, row: dict) -> str:
    """Lijn met jouw schatting, het model en de werkelijke instroom."""
    values = {"you": guess, "model": row["voorspelling"], "actual": row["werkelijk"]}
    low, high = min(values.values()), max(values.values())
    span = (high - low) or 1

    def at(value: float) -> float:
        return 14 + 72 * (value - low) / span if high > low else 50

    count = results_io.format_count
    tags = (
        ("you", f"jij {count(guess)}", 0),
        ("model", f"model {count(row['voorspelling'])}", 46),
        ("actual", f"<b>werkelijk {count(row['werkelijk'])}</b>", None),
    )
    html = []
    for name, text, top in tags:
        x = at(values[name])
        html.append(f'<i class="sp-g-dot {name}" style="left:{x:.1f}%"></i>')
        if top is None:
            # Boven of onder: weg van het bijschrift dat er het dichtst bij staat.
            near_you = abs(x - at(values["you"])) < 34
            top = 46 if near_you and abs(x - at(values["model"])) >= 34 else 0 if not near_you else -16
        html.append(f'<span class="sp-g-tag" style="left:{x:.1f}%;top:{top}px">{text}</span>')
    return f'<div class="sp-g-line">{"".join(html)}</div>'
