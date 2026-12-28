"""Benchmark (#270): hoe goed was het model in eerdere jaren?

Voorspelt afgeronde jaren opnieuw met alleen de kennis van toen, en zet de fout naast die
van *evenveel als vorig jaar*.
"""

from __future__ import annotations

from nicegui import ui

from gui import active_run, benchmark_io, nav, results_io, theme
from gui.components import evidence
from gui.components.layout import page_shell
from gui.components.log_stream import ProcessPanel
from gui.components.states import empty_state, section_title
from gui.state import STATE

#: Standaardweek: begin april, als het model al iets toevoegt en je nog kunt bijsturen.
DEFAULT_WEEK = 14

_CSS = (
    evidence.CSS
    + f"""
.sp-bt {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
.sp-bt th {{ font-size: 12px; font-weight: 600; color: {theme.MUTED}; }}
.sp-bt th, .sp-bt td {{ text-align: right; padding: 9px 12px; font-variant-numeric: tabular-nums; }}
.sp-bt th:first-child, .sp-bt td:first-child {{ text-align: left; padding-left: 0; }}
.sp-bt tbody tr {{ border-top: 1px solid {theme.LINE}; }}
.sp-bt .is-best {{ font-weight: 700; }}
"""
)


def create() -> None:
    """Registreer de route ``/benchmark``."""
    nav.register_route("/benchmark")

    @ui.page("/benchmark")
    def benchmark_page() -> None:
        ui.add_css(_CSS)
        with page_shell(active="/benchmark", title="Benchmark"):
            section_title(
                "Hoe goed was het model in eerdere jaren?",
                "We doen alsof het toen is, voorspellen opnieuw en vergelijken met wat er "
                "echt gebeurde.",
            )
            if not STATE.is_initialised:
                empty_state(
                    icon="leaderboard",
                    title="Nog geen project",
                    message="Start de demo of open een project. Dan kun je het model testen.",
                    action_label="Naar de startpagina",
                    on_action=lambda: ui.navigate.to("/"),
                )
                return
            _BenchmarkView()


class _BenchmarkView:
    """Kies een week, draai de benchmark en toon de uitkomst."""

    def __init__(self) -> None:
        with ui.card().classes("w-full gap-3"):
            with ui.row().classes("w-full items-center gap-4"):
                self._week = (
                    ui.number(
                        "Week van de aanmeldingen",
                        value=DEFAULT_WEEK,
                        min=1,
                        max=52,
                        precision=0,
                        validation={"Kies een week van 1 tot en met 52": _valid_week},
                    )
                    .props("outlined")
                    .classes("w-60")
                )
                self._start = ui.button(
                    "Test het model", icon="play_arrow", on_click=self._run
                ).props("unelevated")
            ui.label(
                "Duurt ongeveer een halve minuut. Probeer ook een vroege en een late week: "
                "hoe later in het seizoen, hoe meer het model weet. Ook vorig jaar aanhouden "
                "is soms een sterke tegenstander."
            ).classes("text-sm").style(f"color:{theme.MUTED}")
            self._panel = ProcessPanel()
        self._results = ui.column().classes("w-full")
        self._render_results()
        self._follow_active_run()

    def _render_results(self) -> None:
        self._results.clear()
        found = benchmark_io.load_summary(STATE.output_dir)
        with self._results:
            if found is None:
                with ui.row().classes("w-full items-center gap-4 no-wrap px-5 py-4").style(
                    f"background:{theme.TINT_PINK}; border-radius:18px"
                ):
                    ui.icon("leaderboard").classes("sp-tile").style(
                        f"background:{theme.NPULS_PINK}; color:{theme.PRIMARY}"
                    )
                    ui.label(
                        "Je hebt het model nog niet getest. De uitkomst verschijnt hier, "
                        "per jaar en in totaal."
                    ).classes("text-sm")
                return
            self._render_summary(found)

    @staticmethod
    def _render_summary(found: dict) -> None:
        percent = results_io.format_percentage
        with ui.card().classes("w-full gap-5"):
            week = f"Voorspeld in week {found['week']}. " if found["week"] else ""
            with ui.column().classes("gap-0"):
                ui.label(evidence.verdict(found["model"], found["vorig_jaar"])).classes(
                    "text-xl font-bold"
                ).props("role=heading aria-level=2")
                ui.label(f"{week}Alle geteste jaren samen.").classes("text-sm").style(
                    f"color:{theme.MUTED}"
                )
            ui.html(evidence.bars_html(found["model"], found["vorig_jaar"])).classes("w-full")
            if found["binnen_marge"] is not None:
                ui.label(
                    f"De werkelijke instroom viel in {percent(found['binnen_marge'])} van de "
                    "gevallen binnen de marge van het model."
                ).classes("text-sm")
            ui.html(_years_table(found["jaren"])).classes("w-full overflow-x-auto")
            evidence.explanation()

    async def _run(self) -> None:
        if not _valid_week(self._week.value):
            self._week.validate()
            return
        self._start.props("loading")
        try:
            returncode = await self._panel.run(
                ["benchmark", "-d", "cwf", "-w", str(int(self._week.value))],
                cwd=STATE.project_dir,
            )
            if returncode == 0 and not self._start.is_deleted:  # pagina nog open
                self._render_results()
        finally:
            self._start.props(remove="loading")

    def _follow_active_run(self) -> None:
        """Toon een benchmark die al loopt."""
        run = active_run.busy(active_run.owner_key())
        if run is None or run.is_prediction:
            return
        run.shown_in.add(ui.context.client.id)
        self._start.props("loading")
        self._panel.follow(run)

        def _check() -> None:
            if run.busy:
                return
            timer.cancel()
            self._start.props(remove="loading")
            if run.state == "success":
                self._render_results()

        timer = ui.timer(0.5, _check)


def _valid_week(value: float | None) -> bool:
    return value is not None and 1 <= value <= 52


def _years_table(years: list[dict]) -> str:
    """Tabel met de fout per testjaar; de kleinste fout is vet."""
    percent = results_io.format_percentage
    body = ""
    for year in years:
        best = min(year["model"], year["vorig_jaar"])
        cells = "".join(
            f'<td class="{"is-best" if year[key] == best else ""}">{percent(year[key], 1)}</td>'
            for key in ("model", "vorig_jaar")
        )
        inside = "—" if year["binnen_marge"] is None else percent(year["binnen_marge"])
        body += f"<tr><td>{year['jaar']}</td>{cells}<td>{inside}</td></tr>"
    return (
        '<table class="sp-bt"><thead><tr><th>Collegejaar</th><th>Model ernaast</th>'
        "<th>Vorig jaar aanhouden</th><th>Binnen de marge</th></tr></thead>"
        f"<tbody>{body}</tbody></table>"
    )
