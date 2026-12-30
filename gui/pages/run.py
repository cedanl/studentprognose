"""Uitvoeren: kies jaar en week en draai de voorspelling met het CWF-model.

Bouwt een ``studentprognose``-commando, vraagt om bevestiging en streamt de uitvoer
live. Loopt er al een run, dan toont de pagina die. De keuzes worden bewaard.
"""

from __future__ import annotations

import datetime

from nicegui import ui

from gui import active_run, config_io, nav, process, theme
from gui.components import train_test_viz
from gui.components.layout import page_shell
from gui.components.log_stream import ProcessPanel
from gui.components.progress_card import ProgressCard
from gui.components.states import empty_state, section_title
from gui.data_upload import DataYearBounds, scan_data_year_bounds
from gui.state import STATE, user_settings
from studentprognose.data.institution_names import institution_label

#: Sleutel waaronder de laatst gebruikte keuzes bewaard worden.
_STORAGE_KEY = "run_settings"

_CURRENT_YEAR: int = datetime.date.today().year

#: Startjaar zolang de echte jaren nog niet uit de projectbestanden te halen zijn.
_FALLBACK_DATA_START: int = _CURRENT_YEAR - 8


def _default_week() -> str:
    """De huidige week; week 53 telt als week 52, net als in de CLI."""
    return str(min(datetime.date.today().isocalendar()[1], 52))


def prefill(*, years: list[int], weeks: str) -> None:
    """Zet jaren en weken klaar op Uitvoeren; de rest blijft staan.

    Args:
        years: Prognosejaren.
        weeks: Weken zoals in het invoerveld (bijv. ``"6 20"``).
    """
    stored = dict(user_settings().get(_STORAGE_KEY, {}))
    user_settings()[_STORAGE_KEY] = {**stored, "years": list(years), "weeks": weeks}


# ---------------------------------------------------------------------------
# Validatiehulpfuncties (pure logica, geen NiceGUI)
# ---------------------------------------------------------------------------


def _validate_weeks(raw: str) -> str | None:
    """Valideer weekinvoer; geeft ``None`` terug als geldig.

    Accepteert: leeg (= deze week), enkelvoudig getal (bijv. ``6``),
    meerdere getallen (``6 10 20``) en bereiksyntaxis (``1:38``).
    """
    if not raw.strip():
        return None
    for token in raw.strip().split():
        if ":" in token:
            parts = token.split(":")
            if len(parts) != 2:
                return f"Ongeldig bereik '{token}' — gebruik bijv. 1:38"
            try:
                n, m = int(parts[0].strip()), int(parts[1].strip())
            except ValueError:
                return f"Ongeldig bereik '{token}' — gebruik bijv. 1:38"
            if not (1 <= n <= 52 and 1 <= m <= 52):
                return f"Weekbereik '{token}': waarden moeten tussen 1 en 52 liggen"
            if n > m:
                return (
                    f"Weekbereik '{token}': begin ({n}) mag niet groter zijn dan einde ({m})"
                )
        else:
            try:
                w = int(token)
            except ValueError:
                return f"'{token}' is geen geldig weeknummer"
            if not (1 <= w <= 52):
                return f"Weeknummer {w} ligt buiten het geldige bereik (1–52)"
    return None


def _weeks_text(raw: str) -> str:
    """Weken in gewone taal: ``"6 10:14"`` wordt ``"week 6, 10 t/m 14"``."""
    tokens = raw.split()
    if not tokens:
        return f"week {_default_week()} (de huidige week)"
    return "week " + ", ".join(t.replace(":", " t/m ") for t in tokens)


# ---------------------------------------------------------------------------
# Route-registratie
# ---------------------------------------------------------------------------


def create() -> None:
    """Registreer de route ``/run``."""
    nav.register_route("/run")

    @ui.page("/run")
    def run_page() -> None:
        ui.add_css(train_test_viz.CSS)
        with page_shell(active="/run", title="Uitvoeren"):
            section_title(
                "Uitvoeren", "Kies het jaar en de week, en volg de voortgang live."
            )
            if not STATE.is_initialised:
                empty_state(
                    icon="folder_off",
                    title="Nog geen project",
                    message="Maak of open eerst een project. Daarna kun je een voorspelling starten.",
                    action_label="Project opzetten",
                    on_action=lambda: ui.navigate.to("/wizard"),
                )
                return
            _RunView()


# ---------------------------------------------------------------------------
# Parameterformulier + runner
# ---------------------------------------------------------------------------


class _RunView:
    """Rendert de keuzes, de voortgang en de uitvoer."""

    def __init__(self) -> None:
        self._bounds: DataYearBounds | None = self._scan_bounds()
        self._data_start, self._data_end, self._forecast_years = self._resolve_years()
        self._config: dict = self._load_config()
        self._excluded_years: list[int] = config_io.excluded_years(
            self._config.get("excluded_data_points", [])
        )
        following = (self._data_end or 0) + 1
        default_year = (
            following if following in self._forecast_years else self._forecast_years[-1]
        )

        # Instellingen van oudere versies (dataset, overgeslagen jaren) tellen niet mee.
        stored = user_settings().get(_STORAGE_KEY, {})
        years = stored.get("years")
        years = years if isinstance(years, list) else []
        self._start_years = [y for y in years if y in self._forecast_years] or [default_year]
        self._start_weeks = str(stored.get("weeks", _default_week()))
        self._start_noetl = bool(stored.get("noetl", False))
        self._start_quiet = bool(stored.get("no_warnings", False))
        self._build()

    # ── Databereik afleiden ────────────────────────────────────────────────────

    @staticmethod
    def _scan_bounds() -> DataYearBounds | None:
        """Bepaal het traindata-bereik uit de projectbestanden (of ``None``)."""
        if not STATE.project_dir:
            return None
        try:
            return scan_data_year_bounds(STATE.project_dir)
        except Exception:
            # Onleesbare of half-geüploade data mag de pagina nooit breken.
            return None

    @staticmethod
    def _load_config() -> dict:
        """Lees de projectconfiguratie (leeg dict als die onleesbaar is)."""
        if not STATE.config_path:
            return {}
        try:
            return config_io.load_config(STATE.config_path)
        except Exception:
            # Onleesbare of nog niet opgeslagen configuratie mag de pagina nooit breken.
            return {}

    def _resolve_years(self) -> tuple[int, int | None, list[int]]:
        """Leid (start-jaar, eind-jaar, prognosejaar-opties) af.

        Zonder gedetecteerd databereik wordt teruggevallen op een generiek
        bereik rond het huidige jaar. ``data_end`` is dan ``None`` (geen
        bovengrens op de training in de visualisatie).
        """
        if self._bounds is None:
            data_start = _FALLBACK_DATA_START
            return data_start, None, list(range(data_start + 1, _CURRENT_YEAR + 4))

        data_start = self._bounds.train_start
        data_end = self._bounds.train_end
        # Prognosejaren lopen van het eerste voorspelbare jaar (minstens één
        # trainingsjaar ervoor) t/m één jaar voorbij het laatste jaar in het
        # oktober-bestand. Dat laatste jaar is het eerste zonder realisatie en
        # dus het verste jaar dat je zinvol kunt voorspellen.
        upper = self._bounds.okt_years[-1] + 1
        return data_start, data_end, list(range(data_start + 1, upper + 1))

    def _range_caption(self) -> str:
        """Uitleg bij de jaren die het model gebruikt."""
        if self._bounds is None:
            return (
                "We konden de jaren nog niet uit je bestanden halen. Voeg telbestanden "
                "en het oktober-bestand toe bij Project."
            )
        b = self._bounds
        return (
            f"Je telbestanden lopen van {b.tel_years[0]} t/m {b.tel_years[-1]}, het "
            f"oktober-bestand van {b.okt_years[0]} t/m {b.okt_years[-1]}. Het model leert "
            "alleen van jaren die in allebei staan."
        )

    # ── UI-opbouw ────────────────────────────────────────────────────────────

    def _institution_banner(self) -> None:
        """Toon voor welke instelling(en) de prognose wordt gemaakt.

        Zonder ``institution_filter`` telt de pipeline alle instellingen in de
        telbestanden bij elkaar op. Dat is zelden de bedoeling, dus maak het
        expliciet zichtbaar vóór de run (#322).
        """
        codes = [str(c) for c in (self._config.get("institution_filter") or [])]
        if not codes and STATE.is_demo:
            # In de demo is alles optellen juist de bedoeling: geen waarschuwing.
            ui.label(
                "De demo telt alle instellingen in de voorbeelddata bij elkaar op."
            ).classes("text-sm").style(f"color:{theme.MUTED}")
            return
        background = theme.TINT_PINK if codes else theme.TINT_YELLOW
        with ui.row().classes(
            "w-full items-center gap-4 no-wrap px-5 py-4 sp-banner"
        ).style(f"background:{background}; border-radius:18px"):
            ui.icon("account_balance" if codes else "warning_amber").classes("sp-tile").style(
                f"background:{theme.NPULS_PINK if codes else theme.NPULS_YELLOW}; color:#000"
            )
            with ui.column().classes("gap-0 grow min-w-0"):
                if codes:
                    names = ", ".join(institution_label(c) for c in codes)
                    ui.label(names).classes("font-semibold")
                    which = "deze instelling" if len(codes) == 1 else "deze instellingen"
                    ui.label(
                        f"De prognose gebruikt alleen de aanmeldingen van {which}."
                    ).classes("text-sm")
                else:
                    ui.label("Je hebt nog geen instelling gekozen").classes("font-semibold")
                    ui.label(
                        "De prognose telt nu alle instellingen in je bestanden bij elkaar op."
                    ).classes("text-sm")
            if not codes:
                ui.button(
                    "Kies je instelling",
                    icon="tune",
                    on_click=lambda: ui.navigate.to("/config"),
                ).props("flat dense color=dark")

    def _build(self) -> None:
        self._institution_banner()

        with ui.card().classes("w-full gap-5"):
            with ui.grid(columns=2).classes("w-full gap-5 sp-form-grid"):
                with ui.column().classes("w-full gap-1"):
                    self._years = (
                        ui.select(
                            options=self._forecast_years,
                            value=self._start_years,
                            multiple=True,
                            label="Collegejaar dat je voorspelt",
                        )
                        .props("outlined use-chips")
                        .classes("w-full")
                    )
                    ui.label("Je mag meer jaren kiezen.").classes("text-xs").style(
                        f"color:{theme.MUTED}"
                    )
                    self._years_error = ui.label("").classes("sp-error").props("role=alert")
                    self._years.on_value_change(lambda _e: self._on_change())

                with ui.column().classes("w-full gap-1"):
                    self._weeks = (
                        ui.input(
                            "Week van de aanmeldingen",
                            value=self._start_weeks,
                            placeholder=f"Leeg = deze week ({_default_week()})",
                        )
                        .props("outlined")
                        .classes("w-full")
                    )
                    ui.label(
                        "Bijvoorbeeld 6, of 6 14 22 voor meer weken, of 1:20 voor een reeks."
                    ).classes("text-xs").style(f"color:{theme.MUTED}")
                    self._weeks_error = ui.label("").classes("sp-error").props("role=alert")
                    self._weeks.on_value_change(lambda _e: self._on_change())

            with ui.column().classes("w-full gap-2"):
                ui.label("Van welke jaren leert het model?").classes("font-semibold")
                self._viz_html = ui.html("").classes("w-full")
                ui.label(self._range_caption()).classes("text-sm").style(
                    f"color:{theme.MUTED}"
                )
                if self._excluded_years:
                    ui.button(
                        "Jaren die niet meetellen aanpassen",
                        icon="tune",
                        on_click=lambda: ui.navigate.to("/config"),
                    ).props("flat dense")

        with ui.row().classes("items-center gap-3"):
            self._start_btn = ui.button(
                "Start voorspelling", icon="play_arrow", on_click=self._confirm
            ).props("unelevated size=16px")
            self._result_slot = ui.row().classes("items-center gap-2")

        self._progress = ProgressCard()
        with ui.column().classes("w-full") as self._panel_container:
            self._panel = ProcessPanel()
        self._panel_container.set_visibility(False)

        self._more_options()
        self._on_change()
        self._follow_active_run()

    def _more_options(self) -> None:
        """Zelden nodig; staat open als er iets van de standaard afwijkt."""
        with (
            ui.card().classes("w-full").style("padding:8px 24px"),
            ui.expansion(
                "Meer opties", icon="tune", value=self._start_noetl or self._start_quiet
            )
            .props("dense")
            .classes("w-full py-2"),
            ui.column().classes("w-full gap-3 pt-3"),
        ):
            self._noetl = ui.checkbox(
                "Sla het inlezen en controleren van de bestanden over", value=self._start_noetl
            )
            ui.label(
                "Scheelt tijd als je bestanden sinds de vorige run niet zijn veranderd."
            ).classes("text-xs -mt-3 ml-10").style(f"color:{theme.MUTED}")
            self._no_warnings = ui.checkbox(
                "Verberg waarschuwingen die je al kent", value=self._start_quiet
            )
            ui.label(
                "Problemen die invloed hebben op de uitkomst blijven altijd zichtbaar."
            ).classes("text-xs -mt-3 ml-10").style(f"color:{theme.MUTED}")
            for box in (self._noetl, self._no_warnings):
                box.on_value_change(lambda _e: self._update_preview())
            with ui.column().classes("w-full gap-1 p-4 rounded-xl").style(
                f"background:{theme.PAGE}"
            ):
                ui.label("Zelfde run vanaf de opdrachtregel").classes(
                    "text-xs font-semibold"
                )
                self._preview = ui.label("").classes("font-mono text-sm break-all")

    # ── Wijzigingen ──────────────────────────────────────────────────────────

    def _selected_years(self) -> list[int]:
        return sorted(self._years.value or [])

    def _errors(self) -> tuple[str, str]:
        """Foutmelding bij het jaar en bij de week; leeg als het klopt."""
        years = "" if self._years.value else "Kies minstens één collegejaar."
        return years, _validate_weeks(self._weeks.value or "") or ""

    def _on_change(self) -> None:
        """Controleer de invoer en werk het jarenoverzicht en het commando bij."""
        errors = self._errors()
        for label, message in zip((self._years_error, self._weeks_error), errors, strict=True):
            label.set_text(message)
            label.set_visibility(bool(message))
        self._start_btn.set_enabled(not any(errors))
        self._viz_html.set_content(
            train_test_viz.render(
                self._selected_years(), self._data_start, self._data_end, self._excluded_years
            )
        )
        self._update_preview()

    def _update_preview(self) -> None:
        self._preview.set_text(process.preview_command(self._current_args()))

    def _current_args(self) -> list[str]:
        return process.build_run_args(
            years=" ".join(str(y) for y in self._selected_years()),
            weeks=self._weeks.value or "",
            noetl=self._noetl.value,
            no_warnings=self._no_warnings.value,
        )

    # ── Starten ──────────────────────────────────────────────────────────────

    def _confirm(self) -> None:
        if any(self._errors()):
            return
        years = ", ".join(str(y) for y in self._selected_years())
        with ui.dialog() as dialog, ui.card().classes("max-w-md"):
            ui.label("Voorspelling starten?").classes("text-lg font-semibold")
            ui.label(
                f"Je voorspelt collegejaar {years} met de aanmeldingen van "
                f"{_weeks_text(self._weeks.value or '')}. Dit vervangt de vorige "
                "resultaten van dit project. Wil je die houden, download ze dan eerst bij "
                "Resultaten."
            ).classes("text-sm")

            async def _run_confirmed() -> None:
                # Async, zodat NiceGUI de coroutine afwacht (een lambda zou 'm droppen).
                dialog.close()
                await self._start()

            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Annuleren", on_click=dialog.close).props("flat")
                ui.button("Starten", on_click=_run_confirmed).props("unelevated")
        dialog.open()

    async def _start(self) -> None:
        user_settings()[_STORAGE_KEY] = {
            "years": self._selected_years(),
            "weeks": self._weeks.value or "",
            "noetl": self._noetl.value,
            "no_warnings": self._no_warnings.value,
        }
        self._result_slot.clear()
        self._start_btn.props("loading")
        self._panel_container.set_visibility(True)
        self._progress.start()
        try:
            returncode = await self._panel.run(
                self._current_args(),
                cwd=STATE.project_dir,
                on_line=self._progress.on_line,
            )
            if self._result_slot.is_deleted:
                return  # pagina intussen verlaten; de balk bovenaan meldt de uitkomst
            self._progress.complete(success=returncode == 0, stopped=self._panel.stopped)
            if returncode == 0:
                self._show_results_link()
        finally:
            self._start_btn.props(remove="loading")

    def _follow_active_run(self) -> None:
        """Toon de run die al loopt, bijvoorbeeld na een bezoek aan een andere pagina."""
        run = active_run.busy(active_run.owner_key())
        if run is None or not run.is_prediction:
            return
        self._panel_container.set_visibility(True)
        self._start_btn.props("loading")
        run.shown_in.add(ui.context.client.id)
        self._progress.follow(run)
        self._panel.follow(run)

        def _check() -> None:
            if run.busy:
                return
            timer.cancel()
            self._start_btn.props(remove="loading")
            if run.state == "success":
                self._show_results_link()

        timer = ui.timer(0.5, _check)

    def _show_results_link(self) -> None:
        with self._result_slot:
            ui.icon("check_circle").props("color=positive size=sm")
            ui.button(
                "Bekijk resultaten",
                icon="insights",
                on_click=lambda: ui.navigate.to("/output"),
            ).props("unelevated")
