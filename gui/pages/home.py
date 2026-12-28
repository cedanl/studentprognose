"""Startpagina: wat de tool doet, de demo in één klik en wat je eraan hebt."""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile

from nicegui import ui

from gui import demo, demodata, hosting, nav, theme
from gui.components import hero_chart
from gui.components.layout import confirm_close_project, page_shell
from gui.components.log_stream import ProcessPanel
from gui.components.progress_card import ProgressCard
from gui.components.states import error_banner
from gui.state import STATE
from gui.use_cases import USE_CASES, UseCase

logger = logging.getLogger(__name__)


_CSS = f"""
.sp-hero {{
  position: relative; overflow: hidden; width: 100%; border-radius: 28px;
  background: {theme.NPULS_PINK}; display: grid; align-items: center; gap: 24px;
  grid-template-columns: minmax(0, 1.05fr) minmax(0, 1fr); padding: 48px;
}}
.sp-hero h1 {{ font-size: clamp(30px, 3.6vw, 46px); line-height: 1.08; font-weight: 700;
  letter-spacing: -.035em; margin: 0; }}
@media (max-width: 899px) {{
  .sp-hero {{ grid-template-columns: minmax(0, 1fr); padding: 28px 24px; }}
}}
.sp-uses {{ display: grid; width: 100%; gap: 12px; grid-template-columns: repeat(3, minmax(0, 1fr)); }}
@media (max-width: 899px) {{ .sp-uses {{ grid-template-columns: minmax(0, 1fr); }} }}
.sp-use {{
  all: unset; box-sizing: border-box; cursor: pointer; display: flex; gap: 14px; padding: 18px;
  background: #fff; border: 1px solid {theme.LINE}; border-radius: 18px;
  transition: border-color .15s, transform .15s;
}}
.sp-use:hover {{ border-color: {theme.NPULS_BLUE}; transform: translateY(-2px); }}
.sp-use:focus-visible {{ outline: 2px solid {theme.NPULS_BLUE}; outline-offset: 2px; }}
.sp-uc-img {{ width: 100%; height: 170px; border-radius: 18px; display: flex; align-items: center;
  justify-content: center; }}
.sp-uc-img img {{ height: 140px; max-width: 80%; }}
.sp-uc-figs {{ display: flex; flex-wrap: wrap; gap: 10px 32px; }}
.sp-uc-figs b {{ display: block; font-size: 28px; line-height: 1.15; letter-spacing: -.02em; }}
.sp-uc-figs div:last-child b {{ color: {theme.PRIMARY}; }}
.sp-uc-figs span {{ font-size: 13px; }}
.sp-uc-bars {{ display: grid; grid-template-columns: max-content 1fr; gap: 6px 12px; align-items: center; font-size: 13px; }}
.sp-uc-bars i {{ display: flex; align-items: center; justify-content: flex-end; height: 24px; border-radius: 0 6px 6px 0;
  padding-right: 8px; font-style: normal; font-weight: 700; background: {theme.SURFACE}; }}
.sp-uc-bars i.now {{ background: {theme.PRIMARY}; color: #fff; }}
"""

#: Tegelkleuren (vlak, icoon) voor de toepassingen, afwisselend uit het palet.
_TILES = [
    (theme.NPULS_BLUE, theme.NPULS_YELLOW),
    (theme.NPULS_YELLOW, theme.NPULS_BLUE),
    (theme.NPULS_GREEN, theme.NPULS_PINK),
    (theme.NPULS_ORANGE, "#000000"),
    (theme.NPULS_PINK, theme.NPULS_BLUE),
    (theme.NPULS_BLUE, theme.NPULS_PINK),
]


def create() -> None:
    """Registreer de route ``/``."""
    nav.register_route("/")

    @ui.page("/")
    def home_page() -> None:
        ui.add_css(_CSS)
        hero_chart.add_assets()
        with page_shell(active="/", title="Start"):
            _HomeView()


class _HomeView:
    """Beheert de startpagina: waardepropositie, intro/CTA's en de één-klik demo."""

    def __init__(self) -> None:
        self._container = ui.column().classes("w-full gap-4")
        self._step_icon: ui.icon | None = None
        self._render_intro()

    def _render_intro(self) -> None:
        self._container.clear()
        with self._container:
            self._render_hero()
            if hosting.is_hosted():
                self._render_hosted_notice()
            self._render_use_cases()

    def _render_hosted_notice(self) -> None:
        """Gehost (#350): wat er met je data gebeurt, in één oogopslag."""
        from gui.auth import current_user, is_anonymous
        from gui.components.states import info_banner

        days = hosting.get_config().retention_days
        where = (
            "Je werkruimte hoort bij deze browser; anderen kunnen er niet bij."
            if is_anonymous(current_user())
            else "Anderen kunnen niet bij je projecten."
        )
        info_banner(
            f"{where} Gebruik geen echte studentgegevens. Projecten worden na "
            f"{days} dagen zonder gebruik verwijderd."
        )

    # ── Hero ──────────────────────────────────────────────────────────────────

    def _render_hero(self) -> None:
        """Waardepropositie met de hoofdactie: de demo, of verder met je project."""
        with ui.element("section").classes("sp-hero"):
            with ui.column().classes("gap-4 items-start"):
                ui.html("<h1>Weet in februari wat september brengt</h1>")
                ui.label(
                    "Studentprognose voorspelt je instroom uit de aanmeldingen bij "
                    "Studielink. Per opleiding, en met de onzekerheid erbij."
                ).classes("text-base").style("line-height:1.6; max-width:44ch;")
                if STATE.is_initialised:
                    self._render_continue()
                else:
                    self._render_start()
            hero_chart.render()

    def _render_start(self) -> None:
        with ui.row().classes("items-center gap-3 mt-2"):
            self._start_btn = ui.button(
                "Probeer direct met demodata", icon="play_arrow", on_click=self._run_demo
            ).props("unelevated size=16px")
            ui.button(
                "Project opzetten", on_click=lambda: ui.navigate.to("/wizard")
            ).props("flat color=black")
        ui.label(
            "De demo gebruikt voorbeelddata en opent meteen: de voorspelling is al uitgerekend."
            if demo.is_ready()
            else "De demo gebruikt voorbeelddata en duurt ongeveer een minuut."
        ).classes("text-sm")

    def _render_continue(self) -> None:
        """Er staat al een project open: ga verder, of begin bewust opnieuw."""
        name = os.path.basename(STATE.project_dir or "") or "Naamloos project"
        route, label = (
            ("/output", "Bekijk resultaten") if STATE.has_output else ("/config", "Ga verder")
        )
        with ui.row().classes("items-center gap-3 mt-2"):
            ui.button(
                label, icon="arrow_forward", on_click=lambda: ui.navigate.to(route)
            ).props("unelevated size=16px")
            ui.button("Opnieuw beginnen", on_click=lambda: confirm_close_project()).props(
                "flat color=black"
            )
        ui.label(
            "De demo staat open." if STATE.is_demo else f"Project {name} staat open."
        ).classes("text-sm")

    # ── Toepassingen ──────────────────────────────────────────────────────────

    def _render_use_cases(self) -> None:
        """Toepassingen als klikbare kaarten, elk met een uitgewerkt voorbeeld."""
        with ui.row().classes("w-full items-baseline justify-between mt-6"):
            ui.label("Wat kun je ermee?").classes("text-2xl font-bold").style(
                "letter-spacing:-.02em"
            )
            ui.button(
                "Zo werkt het",
                icon="schema",
                on_click=lambda: ui.navigate.to("/methodologie"),
            ).props("flat dense")
        with ui.element("div").classes("sp-uses"):
            for case, (bg, fg) in zip(USE_CASES, _TILES, strict=True):
                card = ui.element("button").classes("sp-use").props("type=button")
                card.on("click", lambda c=case, bg=bg: _open_use_case(c, bg))
                with card:
                    with ui.element("div").classes("sp-tile").style(
                        f"background:{bg}; color:{fg}"
                    ):
                        ui.icon(case.icon)
                    with ui.column().classes("gap-1"):
                        ui.label(case.title).classes("font-semibold")
                        ui.label(case.summary).classes("text-sm").style(
                            f"color:{theme.MUTED}; line-height:1.5"
                        )

    # ── Demo-uitvoering ───────────────────────────────────────────────────────

    async def _run_demo(self) -> None:
        """Open de demo: een kopie van het klaargezette exemplaar, of een echte run."""
        if hosting.is_hosted():
            # Gehost (#350): in de eigen opslagplek, zodat de demo als gewoon
            # project terug te vinden is en onder de bewaartermijn valt.
            project_dir = hosting.new_project_dir(STATE.root, create=True)
        else:
            project_dir = tempfile.mkdtemp(prefix="sp-demo-")
        if demo.is_ready() and await self._open_ready_demo(project_dir):
            return
        STATE.project_dir = project_dir
        # Meteen vastleggen: wie intussen naar een andere pagina gaat, ziet zo ook dat
        # dit de demo is.
        STATE.demo_dir = project_dir
        self._step_icon = None

        self._container.clear()
        with self._container:
            with ui.card().classes("w-full"):
                with ui.row().classes("items-center gap-4 no-wrap mb-2"):
                    ui.icon("science").classes("sp-tile").style(
                        f"background:{theme.NPULS_YELLOW}; color:{theme.PRIMARY}"
                    )
                    with ui.column().classes("gap-0"):
                        ui.label("De demo wordt klaargezet").classes("text-lg font-semibold")
                        ui.label(
                            "Dit duurt ongeveer een minuut. Je mag intussen rondkijken: de "
                            "voorspelling loopt door."
                        ).classes("text-sm")

                self._steps = ui.column().classes("w-full gap-2 my-2")
                self._progress = ui.linear_progress(value=0.0, show_value=False)
                self._progress.set_visibility(False)
                self._pipeline_progress = ProgressCard()

                panel = ProcessPanel()

                self._error = ui.column().classes("w-full")

        try:
            self._step("Projectmap aanmaken…")
            if await panel.run(["init"], cwd=project_dir) != 0:
                return

            demo.apply_filtering(project_dir)

            self._step("Demodata downloaden…")
            try:
                await self._download_demodata(project_dir)
            except Exception as exc:  # noqa: BLE001
                self._demo_failed(
                    "De demodata kon niet worden gedownload.",
                    "Controleer je internetverbinding en probeer het opnieuw. "
                    "Je kunt ook direct een project opzetten met je eigen "
                    f"bestanden. Details: {exc}",
                )
                return

            self._step("Het seizoen voorspellen, van week 2 tot en met 22…")
            # Gehost (#350): bij drukte wacht de run in de rij; laat dat zien,
            # want de log met de status staat standaard ingeklapt.
            with self._steps:
                queue_label = ui.label("").classes("text-sm ml-9").style(
                    f"color:{theme.INK}"
                )
            queue_label.set_visibility(False)

            def _on_queue(position: int) -> None:
                queue_label.set_text(
                    f"Het is druk: je staat in de wachtrij op plek {position}. "
                    "De demo start vanzelf; laat deze pagina open."
                )
                queue_label.set_visibility(True)

            def _on_line(line: str) -> None:
                queue_label.set_visibility(False)
                self._pipeline_progress.on_line(line)

            self._pipeline_progress.start()
            rc = await panel.run(
                demo.DEMO_ARGS,
                cwd=project_dir,
                on_line=_on_line,
                on_queue=_on_queue,
            )
            queue_label.set_visibility(False)
            self._pipeline_progress.complete(success=rc == 0, stopped=panel.stopped)
        except Exception as exc:  # noqa: BLE001
            self._demo_failed("De demo kon niet worden voltooid.", f"Details: {exc}")
            return

        if rc == 0:
            self._on_demo_done()
        elif not panel.stopped:
            self._demo_failed(
                "De demo-voorspelling is niet gelukt.",
                "Probeer het opnieuw. Lukt het weer niet, open dan de technische log hierboven.",
            )

    async def _open_ready_demo(self, project_dir: str) -> bool:
        """Kopieer de klaargezette demo en ga naar Resultaten.

        Returns:
            False als het kopiëren niet lukt; dan draait de demo als gewone run.
        """
        self._start_btn.props("loading")
        try:
            await asyncio.to_thread(demo.copy_to, project_dir)
        except OSError:
            logger.exception("De klaargezette demo is niet te kopiëren.")
            self._start_btn.props(remove="loading")
            return False
        STATE.project_dir = project_dir
        STATE.demo_dir = project_dir
        ui.navigate.to("/output")
        return True

    def _demo_failed(self, message: str, hint: str) -> None:
        """Toon een mislukte demo en geef de gebruiker de startpagina terug.

        Het half aangemaakte demoproject wordt losgelaten, zodat de knoppen
        "Project opzetten" en "Probeer direct met demodata" weer werken (#322).
        """
        STATE.project_dir = None
        try:
            with self._error:
                error_banner(message, hint)
                ui.button(
                    "Terug naar start",
                    icon="home",
                    on_click=lambda: ui.navigate.to("/"),
                ).props("unelevated").classes("mt-2")
        except RuntimeError:
            # De gebruiker heeft de pagina al verlaten; niets meer te tonen.
            pass

    def _on_demo_done(self) -> None:
        self._step("Klaar!", done=True)
        with self._steps:
            ui.button(
                "Bekijk resultaten",
                icon="insights",
                on_click=lambda: ui.navigate.to("/output"),
            ).props("unelevated").classes("mt-1")
            # In een levende container: de startknop van de demo bestaat niet meer.
            ui.timer(0.8, lambda: ui.navigate.to("/output"), once=True)

    def _step(self, text: str, *, done: bool = False) -> None:
        """Voeg een stap toe; de vorige is dan klaar en krijgt een vinkje."""
        if self._step_icon is not None:
            self._step_icon.props(remove="color=primary").props("color=positive")
            self._step_icon.set_name("check_circle")
        with self._steps:
            with ui.row().classes("items-center gap-3 py-1"):
                self._step_icon = ui.icon("check_circle" if done else "pending").props(
                    f"color={'positive' if done else 'primary'}"
                ).classes("text-2xl")
                ui.label(text).classes("text-sm" + (" font-semibold" if done else ""))

    async def _download_demodata(self, project_dir: str) -> None:
        dest = os.path.join(project_dir, "data", "input_raw")
        # Echte voortgang i.p.v. een eindeloze balk: de gebruiker ziet of de
        # download vordert of vastzit.
        holder: dict = {"value": 0.0}
        self._progress.props(remove="indeterminate")
        self._progress.set_value(0.0)
        self._progress.set_visibility(True)

        def _tick() -> None:
            frac = max(holder["value"], 0.0)
            self._progress.set_value(frac)
            pct_label.set_text(f"{frac * 100:.0f}% gedownload")

        # Label én timer in een bestaande container aanmaken: de knop waarmee de
        # demo startte is na container.clear() al verwijderd, dus de huidige
        # slot-context is niet meer bruikbaar.
        with self._steps:
            pct_label = ui.label("0% gedownload").classes("text-xs ml-9")
            timer = ui.timer(0.2, _tick)

        def _work() -> None:
            demodata.obtain_demo_data(
                dest, progress_cb=lambda f: holder.__setitem__("value", f)
            )

        try:
            await asyncio.to_thread(_work)
        finally:
            timer.cancel()
            self._progress.set_visibility(False)
            pct_label.delete()


def _open_use_case(case: UseCase, color: str) -> None:
    """Venster met het uitgewerkte voorbeeld van een toepassing.

    Args:
        case: De toepassing.
        color: Kleur van de kaart; de illustratie krijgt de lichte tint ervan.
    """
    tint = {
        theme.NPULS_BLUE: theme.TINT_BLUE,
        theme.NPULS_YELLOW: theme.TINT_YELLOW,
        theme.NPULS_GREEN: theme.TINT_GREEN,
        theme.NPULS_ORANGE: theme.TINT_ORANGE,
        theme.NPULS_PINK: theme.TINT_PINK,
    }[color]
    with ui.dialog() as dialog, ui.card().classes("gap-4").style("width:560px; max-width:96vw"):
        with ui.row().classes("w-full items-center justify-between no-wrap"):
            ui.label(case.title).classes("text-xl font-bold").props("role=heading aria-level=2")
            ui.button(icon="close", on_click=dialog.close).props(
                'flat round dense color=dark aria-label="Sluiten"'
            )
        ui.html(
            f'<div class="sp-uc-img" style="background:{tint}">'
            f'<img src="/gui-assets/illustraties/{case.illustration}" alt=""></div>'
        ).classes("w-full")
        ui.label(case.situation).classes("text-base").style("line-height:1.6")
        if case.figures:
            ui.html(
                '<div class="sp-uc-figs">'
                + "".join(f"<div><b>{n}</b><span>{text}</span></div>" for n, text in case.figures)
                + "</div>"
            )
        if case.bars:
            top = max(n for _name, n in case.bars)
            ui.html(
                '<div class="sp-uc-bars">'
                + "".join(
                    f'<span>{name}</span><i class="{"now" if i == len(case.bars) - 1 else ""}" '
                    f'style="width:{n / top * 100:.0f}%">{n}</i>'
                    for i, (name, n) in enumerate(case.bars)
                )
                + "</div>"
            ).classes("w-full")
        for title, text in (("Zo gebruik je het", case.use), ("Wat de tool niet doet", case.limit)):
            with ui.column().classes("gap-0"):
                ui.label(title).classes("font-semibold")
                ui.label(text).classes("text-sm").style("line-height:1.6")
        ui.label("Voorbeeld met verzonnen cijfers.").classes("text-xs").style(
            f"color:{theme.MUTED}"
        )
    dialog.on("hide", dialog.delete)
    dialog.open()
