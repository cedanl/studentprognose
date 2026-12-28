"""Pipeline-runner (#268): stel parameters in en draai de voorspelling.

Bouwt een ``studentprognose``-commando, toont een live preview, vraagt
bevestiging en streamt de uitvoer live. Parameters worden per sessie bewaard.
"""

from __future__ import annotations

import datetime

from nicegui import ui

from gui import config_io, nav, process, theme, tracks
from gui.components import train_test_viz as tvz
from gui.components.layout import page_shell
from gui.components.log_stream import ProcessPanel
from gui.components.progress_card import ProgressCard
from gui.components.states import empty_state, section_title
from gui.data_upload import DataYearBounds, scan_data_year_bounds
from gui.state import STATE, user_settings
from studentprognose.data.institution_names import institution_label

#: Sleutel waaronder de laatst gebruikte parameters bewaard worden.
_STORAGE_KEY = "run_settings"

_CURRENT_YEAR: int = datetime.date.today().year

#: Fallback-startjaar voor training wanneer het echte databereik (nog) niet uit
#: de projectbestanden afgeleid kan worden — bijv. voordat de data geüpload is.
#: Zodra telbestanden én het oktober-bestand aanwezig zijn, wordt dit vervangen
#: door het werkelijke overlap-bereik (zie ``scan_data_year_bounds``).
_FALLBACK_DATA_START: int = _CURRENT_YEAR - 8


def _default_week() -> str:
    return str(datetime.date.today().isocalendar()[1])


#: De GUI voorspelt altijd eerstejaars; een cohortkeuze is er bewust niet (#328).
#: Een oude cohortkeuze in de opgeslagen run-instellingen wordt genegeerd.
COHORT: str = "Eerstejaars"


_DEFAULTS: dict = {
    "dataset": "CWF",
    "years": [_CURRENT_YEAR],
    "weeks": "38",
    "skip_years": 0,
    "noetl": False,
    "no_warnings": False,
}


_WIZARD_MODE_TO_DATASET = {
    "cumulative": "Cumulatief",
    "individual": "Individueel",
    "both": "Beide",
    "cwf": "CWF",
}


_DATASET_TO_WIZARD_MODE = {v: k for k, v in _WIZARD_MODE_TO_DATASET.items()}


def stored_wizard_mode() -> str | None:
    """Geef de wizardmodus die hoort bij de opgeslagen run-dataset.

    De modus wordt alleen in de wizard gekozen; Uitvoeren toont hem slechts.
    Zo openen beide pagina's altijd met dezelfde keuze, ook na een herstart.

    Returns:
        Wizardmodus (``cumulative``/``individual``/``both``/``cwf``) of
        ``None`` als er nog niets is opgeslagen.
    """
    stored = user_settings().get(_STORAGE_KEY, {})
    return _DATASET_TO_WIZARD_MODE.get(stored.get("dataset"))


def remember_wizard_mode(mode: str) -> None:
    """Neem een in de wizard gekozen modus over als dataset op Uitvoeren.

    De Uitvoeren-pagina bewaart zijn instellingen in ``user_settings()``
    (blijft bestaan over herstarts). Zonder deze koppeling zou een expliciete
    modusklik in de wizard genegeerd worden zodra er al eens is gedraaid.

    Args:
        mode: Wizardmodus (``cumulative``/``individual``/``both``/``cwf``).
    """
    dataset = _WIZARD_MODE_TO_DATASET.get(mode)
    if dataset is None:
        return
    stored = dict(user_settings().get(_STORAGE_KEY, {}))
    if stored.get("dataset") == dataset:
        return  # niets gewijzigd: niet opnieuw wegschrijven
    stored["dataset"] = dataset
    user_settings()[_STORAGE_KEY] = stored


def prefill(*, dataset: str, years: list[int], weeks: str) -> None:
    """Zet jaren, weken en dataset klaar op Uitvoeren; de rest blijft staan.

    Args:
        dataset: GUI-label van de dataset (bijv. ``CWF``).
        years: Prognosejaren.
        weeks: Weken zoals in het invoerveld (bijv. ``"6 20"``).
    """
    stored = dict(user_settings().get(_STORAGE_KEY, {}))
    user_settings()[_STORAGE_KEY] = {
        **stored,
        "dataset": dataset,
        "years": list(years),
        "weeks": weeks,
    }


# ---------------------------------------------------------------------------
# Validatiehulpfuncties (pure logica, geen NiceGUI)
# ---------------------------------------------------------------------------


def _validate_weeks(raw: str) -> str | None:
    """Valideer weekinvoer; geeft ``None`` terug als geldig.

    Accepteert: leeg (= alle weken), enkelvoudig getal (bijv. ``6``),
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


def _max_skip(min_forecast_year: int, data_start: int) -> int:
    """Bereken het maximum aantal te overslaan jaren voor backtesting.

    Minstens één trainingsjaar (vanaf ``data_start``) moet overblijven.
    """
    return max(0, min_forecast_year - data_start - 1)


# ---------------------------------------------------------------------------
# Route-registratie
# ---------------------------------------------------------------------------


def create() -> None:
    """Registreer de route ``/run``."""
    nav.register_route("/run")

    @ui.page("/run")
    def run_page() -> None:
        with page_shell(active="/run", title="Uitvoeren"):
            section_title(
                "Uitvoeren", "Stel de voorspelling in en volg de voortgang live."
            )
            if not STATE.is_initialised:
                empty_state(
                    icon="folder_off",
                    title="Nog geen project",
                    message="Kies eerst een project voordat je de pipeline draait.",
                    action_label="Project opzetten",
                    on_action=lambda: ui.navigate.to("/wizard"),
                )
                return
            _RunView()


# ---------------------------------------------------------------------------
# Parameterformulier + runner
# ---------------------------------------------------------------------------


class _RunView:
    """Rendert het parameterformulier, de preview en de runner."""

    def __init__(self) -> None:
        # Leid het echte traindata-bereik af uit de projectbestanden (overlap
        # tussen telbestanden en oktober-bestand). Valt terug op een generiek
        # bereik zolang de data nog niet is geüpload.
        self._bounds: DataYearBounds | None = self._scan_bounds()
        self._data_start, self._data_end, self._forecast_years = self._resolve_years()
        self._config: dict = self._load_config()
        self._excluded_years: list[int] = config_io.excluded_years(
            self._config.get("excluded_data_points", [])
        )
        self._default_year: int = (
            self._data_end + 1
            if self._data_end is not None and (self._data_end + 1) in self._forecast_years
            else self._forecast_years[-1]
        )

        stored = dict(user_settings().get(_STORAGE_KEY, {}))

        # Achterwaartse compatibiliteit: years was vroeger een string.
        raw_years = stored.get("years", [self._default_year])
        if isinstance(raw_years, str):
            parsed = [int(x) for x in raw_years.strip().split() if x.isdigit()]
            raw_years = parsed if parsed else [self._default_year]
        # Filter opgeslagen jaren tot het geldige bereik.
        stored["years"] = [y for y in raw_years if y in self._forecast_years] or [
            self._default_year
        ]

        self._settings = {**_DEFAULTS, **stored}

        # Gebruik huidige weeknummer als standaard wanneer er nog niets is opgeslagen.
        if "weeks" not in stored:
            self._settings["weeks"] = _default_week()

        # Als er nog geen opgeslagen instellingen zijn maar de wizard heeft een
        # modus gekozen, gebruik die als standaard voor de dataset-dropdown.
        if not user_settings().get(_STORAGE_KEY):
            wizard_mode = getattr(STATE, "wizard_mode", None)
            if wizard_mode:
                self._settings["dataset"] = _WIZARD_MODE_TO_DATASET.get(
                    wizard_mode, _DEFAULTS["dataset"]
                )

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
        """Leesbare toelichting op het gedetecteerde traindata-bereik."""
        if self._bounds is None:
            return (
                "Databereik nog niet gedetecteerd — upload telbestanden én het "
                "oktober-bestand om het traindata-bereik automatisch af te leiden."
            )
        b = self._bounds
        return (
            f"Traindata-bereik {b.train_start}–{b.train_end}, automatisch afgeleid "
            f"uit de overlap tussen telbestanden ({b.tel_years[0]}–{b.tel_years[-1]}) "
            f"en het oktober-bestand ({b.okt_years[0]}–{b.okt_years[-1]})."
        )

    def _excl_years_banner(self) -> None:
        """Toon welke jaren de actieve configuratie van de trainingsdata uitsluit."""
        years = self._excluded_years
        label = (
            f"Uitgesloten jaren — {len(years)} jaar/jaren"
            if years
            else "Uitgesloten jaren — geen"
        )
        border_color = theme.NEGATIVE if years else "#e0e0e0"
        with ui.expansion(label, icon="block" if years else "check_circle").classes(
            "w-full"
        ).style(
            "background: white; border-radius: 14px; overflow: hidden; "
            f"border: 1px solid {border_color}40;"
        ):
            if years:
                ui.label(
                    "Deze jaren zijn uitgesloten van de trainingsdata (via "
                    "Configuratie › Geavanceerd › Uitsluitingsregels). Het "
                    "prognosejaar zelf wordt hierbij altijd beschermd."
                ).classes("text-sm opacity-60 mb-2")
                with ui.row().classes("gap-2 flex-wrap"):
                    for y in years:
                        with ui.row().classes(
                            "items-center gap-1 px-3 py-1 rounded-full no-wrap"
                        ).style(
                            f"background: {theme.WARNING}18; "
                            f"border: 1px solid {theme.WARNING}40;"
                        ):
                            ui.label(str(y)).classes(
                                "text-sm font-medium font-mono"
                            ).style(f"color: {theme.WARNING_TEXT}")
            else:
                ui.label(
                    "Er zijn geen probleemjaren (bijv. COVID) uitgesloten van de "
                    "trainingsdata."
                ).classes("text-sm opacity-60")
            if nav.is_available("/config"):
                ui.button(
                    "Wijzig in Configuratie",
                    icon="tune",
                    on_click=lambda: ui.navigate.to("/config"),
                ).props("flat dense color=accent").classes("mt-2")

    # ── UI-opbouw ────────────────────────────────────────────────────────────

    def _institution_banner(self) -> None:
        """Toon voor welke instelling(en) de prognose wordt gemaakt.

        Zonder ``institution_filter`` telt de pipeline alle instellingen in de
        telbestanden bij elkaar op. Dat is zelden de bedoeling, dus maak het
        expliciet zichtbaar vóór de run (#322).
        """
        codes = [str(c) for c in (self._config.get("institution_filter") or [])]
        names = [institution_label(c) for c in codes]
        color = theme.ACCENT if codes else theme.WARNING
        with ui.row().classes("w-full items-center gap-3 no-wrap px-5 py-3 sp-banner").style(
            "background: white; border-radius: 18px; "
            f"border: 1px solid {theme.LINE};"
        ):
            ui.icon("account_balance" if codes else "warning_amber").classes(
                "text-xl"
            ).style(f"color: {color}")
            with ui.column().classes("gap-0 grow"):
                if codes:
                    ui.label(f"Instelling: {', '.join(names)}").classes("font-medium")
                    which = "deze instelling" if len(codes) == 1 else "deze instellingen"
                    ui.label(
                        f"De prognose gebruikt alleen de teldata van {which}."
                    ).classes("text-sm opacity-60")
                else:
                    ui.label("Geen instelling gekozen").classes("font-medium")
                    ui.label(
                        "De prognose telt alle instellingen in je telbestanden bij "
                        "elkaar op. Kies je instelling in Configuratie › Basis."
                    ).classes("text-sm opacity-70")
            if not codes and nav.is_available("/config"):
                ui.button(
                    "Kies instelling",
                    icon="tune",
                    on_click=lambda: ui.navigate.to("/config"),
                ).props("flat dense color=accent")

    def _build(self) -> None:
        self._institution_banner()
        # Uitgesloten jaren raken de uitkomst, dus die staan altijd in beeld. Zijn
        # ze er niet, dan volstaat een regel bij de extra opties.
        if self._excluded_years:
            self._excl_years_banner()

        with ui.card().classes("w-full"):
            with ui.grid(columns=2).classes("w-full gap-4 sp-form-grid"):

                # ── Dataset ─────────────────────────────────────────────────
                # Alleen-lezen: de modus kies je in 1. Project (wizard), zodat
                # de keuze niet dubbel gemaakt wordt en altijd past bij de
                # geüploade bestanden.
                with ui.row().classes("w-full items-center gap-2 no-wrap"):
                    self._dataset = (
                        ui.select(
                            ["Cumulatief", "Individueel", "Beide", "CWF"],
                            value=self._settings["dataset"],
                            label="Dataset (gekozen in 1. Project)",
                        )
                        .props("readonly hide-dropdown-icon")
                        .classes("grow")
                    )
                    self._dataset.tooltip(
                        "De dataset kies je in stap 1. Project, samen met de "
                        "bestanden die erbij horen."
                    )
                    ui.button(
                        "Wijzigen",
                        icon="edit",
                        on_click=lambda: ui.navigate.to("/wizard"),
                    ).props("flat dense color=accent")
                self._dataset.on_value_change(
                    lambda _e: (
                        self._update_dataset_hint(),
                        self._apply_dataset_constraints(),
                        self._update_preview(),
                    )
                )

                # ── Cohort: vast eerstejaars, geen keuze (#328) ─────────────
                with ui.row().classes("w-full items-center gap-2 no-wrap"):
                    ui.icon("school").style(f"color: {theme.ACCENT}; font-size: 20px;")
                    with ui.column().classes("gap-0"):
                        ui.label("Cohort").classes("text-xs opacity-60")
                        ui.label(COHORT).classes("font-medium")

                # ── Prognosejaren (dropdown + bereik-helper) ─────────────────
                with ui.column().classes("w-full gap-0"):
                    self._years = (
                        ui.select(
                            options=self._forecast_years,
                            value=list(self._settings["years"]),
                            multiple=True,
                            label="Prognosejaren",
                        )
                        .props("use-chips")
                        .classes("w-full")
                    )
                    self._years.tooltip(
                        "Het academisch jaar waarvoor de prognose wordt gemaakt. "
                        "Meerdere jaren tegelijk zijn mogelijk."
                    )
                    self._years_error = (
                        ui.label("")
                        .classes("text-xs mt-0.5 font-medium")
                        .style(f"color: {theme.NEGATIVE}")
                    )
                    self._years_error.set_visibility(False)
                    self._years.on_value_change(lambda _e: self._on_years_change())


                # ── Weken (tekstveld + inline validatie + aanbevolen-hint) ──
                with ui.column().classes("w-full gap-0"):
                    with ui.row().classes("items-center gap-2 mb-0.5"):
                        pass  # spacer — label zit in het input-widget zelf
                    self._weeks = ui.input(
                        "Weken",
                        value=self._settings["weeks"],
                        placeholder="bijv. 6 of 1:38  (leeg = alle weken)",
                    ).classes("w-full")
                    self._weeks.tooltip(
                        "Weeknummer van de aanmeldpeildatum (1–52). "
                        "Gebruik bereiknotatie als 1:38 voor meerdere weken."
                    )
                    self._weeks_error = (
                        ui.label("")
                        .classes("text-xs mt-0.5 font-medium")
                        .style(f"color: {theme.NEGATIVE}")
                    )
                    self._weeks_error.set_visibility(False)
                    self._weeks.on_value_change(lambda _e: self._on_weeks_change())

            # ── Dataset-hint ─────────────────────────────────────────────────
            with ui.row().classes("items-start gap-2 w-full no-wrap"):
                self._dataset_hint_icon = (
                    ui.icon("info")
                    .classes("text-sm flex-none mt-0.5")
                    .style(f"color: {theme.ACCENT}")
                )
                self._dataset_hint = ui.label("").classes("text-sm opacity-80 grow")
            self._conflict_label = (
                ui.label("")
                .classes("text-sm font-medium")
                .style(f"color: {theme.NEGATIVE}")
            )
            self._conflict_label.set_visibility(False)
            self._update_dataset_hint()

        # ── Dataverdeling-visualisatie ────────────────────────────────────────
        with ui.card().classes("w-full"):
            ui.label("Van welke jaren leert het model?").classes("font-semibold")
            self._viz_html = ui.html("").classes("w-full")
            with ui.row().classes("items-start gap-1.5 mt-2 no-wrap"):
                ui.icon(
                    "info" if self._bounds is not None else "warning_amber"
                ).classes("text-sm flex-none mt-0.5").style(
                    f"color: {theme.ACCENT if self._bounds is not None else theme.WARNING}"
                )
                ui.label(self._range_caption()).classes(
                    "text-xs opacity-70 leading-snug"
                )

        # ── Meer opties ──────────────────────────────────────────────────────
        # Zelden nodig; open als er iets van de standaard afwijkt.
        changed = bool(
            self._settings["skip_years"]
            or self._settings["noetl"]
            or self._settings["no_warnings"]
        )
        with ui.card().classes("w-full").style("padding:8px 24px"):
            with (
                ui.expansion("Meer opties", icon="tune", value=changed)
                .props("dense")
                .classes("w-full py-2"),
                ui.column().classes("w-full gap-4 pt-3"),
            ):
                # ── Jaren overslaan — max afhankelijk van jarenselectie ──────
                with ui.column().classes("w-full max-w-md gap-0"):
                    self._skip_years = ui.number(
                        "Jaren overslaan (backtesting)",
                        value=self._settings["skip_years"],
                        min=0,
                    ).classes("w-full")
                    self._skip_years.tooltip(
                        "Aantal jaren vóór het prognosejaar dat als testset wordt "
                        "achtergehouden voor backtesting. 0 = geen backtest."
                    )
                    self._skip_hint = ui.label("").classes("text-xs opacity-60 mt-0.5")
                    self._skip_years.on_value_change(lambda _e: self._update_preview())

                # ── Checkboxen ──────────────────────────────────────────────────
                with ui.row().classes("w-full gap-6 mt-2"):
                    self._noetl = ui.checkbox(
                        "ETL overslaan", value=self._settings["noetl"]
                    )
                    self._noetl.tooltip(
                        "Sla ETL én validatie over (--noetl). "
                        "Gebruik dit alleen als de data al eerder is verwerkt."
                    )
                    self._no_warnings = ui.checkbox(
                        "Waarschuwingen onderdrukken", value=self._settings["no_warnings"]
                    )
                    self._no_warnings.tooltip(
                        "Onderdruk UserWarning-meldingen over historisch realisme en ontbrekende "
                        "lag-fallback (--no-warnings). Gebruik dit als de warnings bekend zijn. "
                        "Problemen die de run normaal zouden stoppen, blijven altijd zichtbaar."
                    )
                    for cb in (self._noetl, self._no_warnings):
                        cb.on_value_change(lambda _e: self._update_preview())
                ui.label(
                    "Elke run maakt ook de interactieve dashboards; je opent ze via "
                    "Resultaten. Gevonden datakwaliteitsproblemen verschijnen in het "
                    "logboek; de run gaat dan toch door, omdat de GUI geen vragen "
                    "tussendoor kan stellen."
                ).classes("text-xs opacity-60")

                if not self._excluded_years:
                    self._excl_years_banner()

                with ui.column().classes("w-full gap-1 p-4 rounded-xl").style(
                    f"background:{theme.PAGE}"
                ):
                    ui.label("Zelfde run vanaf de opdrachtregel").classes(
                        "text-xs font-semibold"
                    )
                    self._preview = ui.label("").classes("font-mono text-sm break-all")

        with ui.row().classes("items-center gap-3"):
            self._start_btn = ui.button(
                "Start voorspelling", icon="play_arrow", on_click=self._confirm
            ).props("unelevated size=16px")
            self._result_slot = ui.row().classes("items-center gap-2")

        self._progress = ProgressCard()
        with ui.column().classes("w-full") as self._panel_container:
            self._panel = ProcessPanel()
        self._panel_container.set_visibility(False)

        # Initialiseer skip-hint, weeks-validatie en preview op basis van
        # opgeslagen waarden.
        self._apply_dataset_constraints()
        self._on_weeks_change()
        self._on_years_change()  # roept ook _update_preview() aan

    # ── Parameterwijzigingen ──────────────────────────────────────────────────

    def _on_years_change(self) -> None:
        """Ververs skip-max, inline feedback en preview bij jarenselectie."""
        selected = sorted(self._years.value or [])

        if not selected:
            self._years_error.set_text("Selecteer minstens één prognosejaar.")
            self._years_error.set_visibility(True)
            self._skip_years.props("max=0")
            self._skip_years.set_value(0)
            self._skip_hint.set_text("")
        else:
            self._years_error.set_visibility(False)
            mx = _max_skip(min(selected), self._data_start)
            # Pas de max-prop aan zodat het veld zelf ook klaagt bij overschrijding.
            self._skip_years.props(f"max={mx}")
            # Klem de huidige waarde als die nu buiten het geldige bereik valt.
            cur = int(self._skip_years.value or 0)
            if cur > mx:
                self._skip_years.set_value(mx)
            # Trainingsdata eindigt vlak vóór de prognose, maar nooit voorbij het
            # laatste jaar met realisatiedata (overlap-eindjaar).
            train_end = min(selected) - 1
            if self._data_end is not None:
                train_end = min(train_end, self._data_end)
            # Informatieve hint over het backtesting-bereik.
            if mx == 0:
                self._skip_hint.set_text(
                    f"Backtest niet mogelijk — prognose {min(selected)} "
                    f"ligt direct na traindata ({self._data_start})."
                )
            else:
                self._skip_hint.set_text(
                    f"Max. {mx} jaar  ·  traindata {self._data_start}–{train_end}."
                )

        self._update_preview()

    def _on_weeks_change(self) -> None:
        """Valideer weekinvoer, toon inline foutmelding en pas aanbevolen-hint aan."""
        val = (self._weeks.value or "").strip()
        err = _validate_weeks(val)
        if err:
            self._weeks_error.set_text(err)
            self._weeks_error.set_visibility(True)
        else:
            self._weeks_error.set_visibility(False)
        self._update_preview()

    # ── Preview + visualisatie ────────────────────────────────────────────────

    def _years_as_str(self) -> str:
        """Geef de geselecteerde jaren terug als spatie-gescheiden string."""
        return " ".join(str(y) for y in sorted(self._years.value or []))

    def _current_args(self) -> list[str]:
        return process.build_run_args(
            dataset=self._dataset.value,
            cohort=COHORT,
            years=self._years_as_str(),
            weeks=self._weeks.value or "",
            skip_years=int(self._skip_years.value or 0),
            noetl=self._noetl.value,
            # Altijd dashboards: zo hoort het dashboard op Resultaten altijd bij
            # de laatste run en blijft er geen verouderd exemplaar staan (#322).
            dashboard=True,
            no_warnings=self._no_warnings.value,
            # Altijd --yes: de GUI start de CLI zonder interactieve invoer, dus
            # een validatieprompt kan nooit beantwoord worden (#322).
            yes=True,
        )

    def _update_dataset_hint(self) -> None:
        t = tracks.track(self._dataset.value)
        if t is None:
            self._dataset_hint.set_text("")
            return
        self._dataset_hint.set_text(f"{t.label} — {t.short}")

    def _conflicts(self) -> list[str]:
        return process.run_conflicts(
            dataset=self._dataset.value,
            cohort=COHORT,
            skip_years=int(self._skip_years.value or 0),
            project_dir=STATE.project_dir,
            config=self._config,
        )

    def _apply_dataset_constraints(self) -> None:
        """Schakel opties uit die het gekozen model niet ondersteunt."""
        if self._dataset.value == "CWF":
            # CWF kent geen backtest (de CLI weigert -sk): veld op 0 en uit.
            if int(self._skip_years.value or 0) != 0:
                self._skip_years.set_value(0)
            self._skip_years.disable()
            self._skip_years.tooltip("Het CWF-model ondersteunt geen backtest.")
        else:
            self._skip_years.enable()

    def _update_preview(self) -> None:
        self._preview.set_text(process.preview_command(self._current_args()))
        conflicts = self._conflicts()
        self._conflict_label.set_text(" ".join(conflicts))
        self._conflict_label.set_visibility(bool(conflicts))
        self._update_viz()

    def _update_viz(self) -> None:
        skip = int(self._skip_years.value or 0)
        weeks = self._weeks.value or ""
        self._viz_html.set_content(
            tvz.render_v1(
                self._years_as_str(),
                skip,
                weeks,
                self._data_start,
                self._data_end,
                self._excluded_years,
            )
        )

    # ── Validatie ────────────────────────────────────────────────────────────

    def _validate_params(self) -> list[str]:
        """Valideer alle parameters; leeg = alles geldig."""
        errors: list[str] = []

        selected = sorted(self._years.value or [])
        if not selected:
            errors.append("Selecteer minstens één prognosejaar.")
        else:
            skip = int(self._skip_years.value or 0)
            mx = _max_skip(min(selected), self._data_start)
            if skip > mx:
                errors.append(
                    f"Jaren overslaan ({skip}) is te groot voor prognosejaar"
                    f" {min(selected)}. Maximum is {mx}"
                    f" (traindata begint in {self._data_start})."
                )

        weeks_err = _validate_weeks(self._weeks.value or "")
        if weeks_err:
            errors.append(f"Weken: {weeks_err}")

        errors.extend(self._conflicts())
        return errors

    # ── Persistentie ─────────────────────────────────────────────────────────

    def _persist(self) -> None:
        user_settings()[_STORAGE_KEY] = {
            "dataset": self._dataset.value,
            "years": list(self._years.value or []),
            "weeks": self._weeks.value or "",
            "skip_years": int(self._skip_years.value or 0),
            "noetl": self._noetl.value,
            "no_warnings": self._no_warnings.value,
        }

    # ── Starten ──────────────────────────────────────────────────────────────

    def _confirm(self) -> None:
        # Valideer eerst; toon foutpopup bij ongeldige invoer.
        errors = self._validate_params()
        if errors:
            with ui.dialog() as err_dialog, ui.card().classes("max-w-lg w-full"):
                with ui.row().classes("items-center gap-2 mb-2"):
                    ui.icon("error_outline").props("color=negative size=sm")
                    ui.label("Ongeldige parameterinvoer").classes(
                        "text-base font-semibold"
                    )
                with ui.column().classes("w-full gap-2 my-1"):
                    for msg in errors:
                        with ui.row().classes("items-start gap-2 no-wrap"):
                            ui.icon("chevron_right").classes(
                                "text-sm flex-none mt-0.5"
                            ).style(f"color: {theme.NEGATIVE}")
                            ui.label(msg).classes("text-sm leading-snug")
                ui.separator().classes("my-1")
                with ui.row().classes("w-full justify-end"):
                    ui.button("Aanpassen", on_click=err_dialog.close).props(
                        "unelevated"
                    )
            err_dialog.open()
            return

        with ui.dialog() as dialog, ui.card():
            ui.label("Deze voorspelling uitvoeren?").classes("text-lg font-medium")
            ui.label(self._summary()).classes("text-sm")

            async def _run_confirmed() -> None:
                # Sluit de dialoog en start de run; als async handler zodat de
                # coroutine daadwerkelijk geawait wordt (een lambda zou 'm droppen).
                dialog.close()
                await self._start()

            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Annuleren", on_click=dialog.close).props("flat")
                ui.button("Uitvoeren", on_click=_run_confirmed).props("unelevated")
        dialog.open()

    def _summary(self) -> str:
        """Vat de run samen in gewone taal, voor de bevestiging."""
        years = ", ".join(str(y) for y in sorted(self._years.value or []))
        weeks = (self._weeks.value or "").strip()
        when = f"week {', '.join(weeks.split()).replace(':', ' t/m ')}" if weeks else "alle weken"
        return (
            f"{self._dataset.value}-model voor collegejaar {years}, {when}. Een "
            "geslaagde run vervangt de vorige resultaten van dit project."
        )

    async def _start(self) -> None:
        self._persist()
        self._result_slot.clear()
        self._start_btn.props("loading")
        self._panel_container.set_visibility(True)
        self._progress.start()
        try:
            args = self._current_args()
            returncode = await self._panel.run(
                args,
                cwd=STATE.project_dir,
                on_line=self._progress.on_line,
            )
            self._progress.complete(success=returncode == 0, stopped=self._panel.stopped)
            if returncode == 0:
                self._show_results_link()
        finally:
            self._start_btn.props(remove="loading")

    def _show_results_link(self) -> None:
        with self._result_slot:
            ui.icon("check_circle").props("color=positive")
            if nav.is_available("/output"):
                ui.button(
                    "Bekijk resultaten",
                    icon="insights",
                    on_click=lambda: ui.navigate.to("/output"),
                ).props("unelevated")
            else:
                ui.label("Voorspelling klaar.").classes("text-positive")
