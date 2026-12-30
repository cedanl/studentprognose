"""Resultatenoverzicht (#269).

Toont na een run de totale voorspelling, een grafiek met de marge per opleiding en
een tabel met zoeken en filters. Een klik op een opleiding opent een zijpaneel met
toelichting en aanmeldverloop. Bij meerdere voorspelweken loopt een schuif door het
seizoen; alles op de pagina gaat over de gekozen week (#355).
"""

from __future__ import annotations

import datetime
import logging
import os
from urllib.parse import urlencode

from nicegui import run, ui

from gui import applicant_curve, demo, hosting, nav, project_results, results_io, run_history, theme
from gui.components import charts, evidence, tour
from gui.components.layout import confirm_close_project, page_shell
from gui.components.states import empty_state, error_banner
from gui.components.style import pill_html
from gui.state import STATE, user_settings
from gui.theme import ACCENT, MUTED

#: CWF-labels, van betrouwbaar naar onzeker.
_LABELS = ("Groen", "Oranje", "Rood")

#: Lopend jaar en weken die na de demo op Uitvoeren klaarstaan.
_NEXT_YEAR = 2026
_NEXT_WEEKS = "6 10 14 18"

#: Zoveel opleidingen toont de grafiek; de tabel toont ze allemaal.
_CHART_ROWS = 12

#: Tijd (seconden) per week bij het afspelen van het seizoen.
_PLAY_INTERVAL_S = 1.4

logger = logging.getLogger(__name__)

#: Onthoudt dat iemand de rondleiding al heeft gezien.
_TOUR_KEY = "tour_seen"

#: Rondleiding: CSS-klasse van het onderdeel, titel, uitleg.
_TOUR = [
    (
        ".sp-t-total",
        "Zoveel studenten verwacht het model",
        "Dit is de prognose voor alle opleidingen samen, op basis van de aanmeldingen in de "
        "gekozen week. Is de uitkomst al bekend, dan staat die eronder.",
    ),
    (
        ".sp-t-week",
        "Speel het seizoen af",
        "Schuif van week naar week, of druk op de afspeelknop. Je ziet de prognose "
        "verschuiven als er meer aanmeldingen binnenkomen.",
    ),
    (
        ".sp-t-labels",
        "Hoe zeker is het?",
        "Elke opleiding krijgt een label. Groen is waarschijnlijk solide, Oranje is een "
        "bruikbare indicatie en Rood is alleen een eerste indruk.",
    ),
    (
        ".sp-t-programmes",
        "Klik op een opleiding",
        "Je ziet dan waarom het label zo is, hoe de aanmeldingen lopen en wat er gebeurt bij "
        "meer of minder aanmeldingen. Je kunt er ook een A4 van maken.",
    ),
]


def create() -> None:
    """Registreer de route ``/output``."""
    nav.register_route("/output")

    @ui.page("/output")
    def output_page() -> None:
        tour.add_assets()
        ui.add_css(evidence.CSS)
        with page_shell(active="/output", title="Resultaten"):
            _RunHistoryView()


class _RunHistoryView:
    """Run-selector + resultatenweergave.

    Bouwt een dropdown van alle beschikbare runs (huidige + historisch) en
    rendert de bijbehorende :class:`_ResultsView` in een wisselbaar container.
    """

    def __init__(self) -> None:
        # Huidige project-run
        current_files: list[tuple[str, str]] = []
        if STATE.is_initialised and STATE.output_dir:
            current_files = results_io.find_output_files(STATE.output_dir)

        # Historische runs uit tmp/ (lokaal) of de eigen projectmap (gehost)
        # Gehost (#350): alleen eigen runs, uit de eigen opslagplek.
        history = run_history.find_historical_runs(
            exclude_dir=STATE.project_dir if STATE.is_initialised else None,
            root=STATE.root,
        )

        # Bouw opties: {output_dir: label}
        options: dict[str, str] = {}
        if current_files and STATE.output_dir:
            created = run_history.created_at(STATE.project_dir or "")
            when = f", gemaakt op {run_history.RunEntry('', created, 0).label}" if created else ""
            options[STATE.output_dir] = ("De demo" if STATE.is_demo else "Dit project") + when
        for entry in history:
            options[entry.output_dir] = f"Eerder project van {entry.label}"

        if not options:
            self._show_empty()
            return

        first_dir = next(iter(options))
        self._current_output_dir = STATE.output_dir if STATE.is_initialised else None

        # Dropdown bovenaan — DOM-volgorde: selector → banner → resultaten.
        if len(options) > 1:
            ui.select(
                options,
                value=first_dir,
                label="Resultaten van",
                on_change=lambda e: self._load(e.value),
            ).props("outlined dense bg-color=white").classes("w-full max-w-md")

        self._banner_slot = ui.row().classes("w-full")
        self._area = ui.column().classes("w-full gap-4")
        self._load(first_dir)

    def _load(self, output_dir: str) -> None:
        self._banner_slot.clear()
        self._area.clear()

        is_historical = self._current_output_dir is None or (
            os.path.realpath(output_dir)
            != os.path.realpath(self._current_output_dir)
        )
        if is_historical:
            with self._banner_slot:
                with ui.row().classes("items-center gap-2 py-1 no-wrap"):
                    ui.icon("history").style(f"color:{MUTED}")
                    ui.label(
                        "Je bekijkt een eerder project. Het project dat je open hebt, blijft open."
                    ).classes("text-sm")

        with self._area:
            files = results_io.find_output_files(output_dir)
            if files:
                _ResultsView(files)
                if STATE.is_demo and not is_historical:
                    _render_demo_next_steps()
                    if not user_settings().get(_TOUR_KEY):
                        user_settings()[_TOUR_KEY] = True
                        tour.start(_TOUR, delay_ms=1200)
            else:
                error_banner(
                    "Hier staan geen resultaten.",
                    "Misschien is de voorspelling niet afgerond. Start hem opnieuw bij Uitvoeren.",
                )

    def _show_empty(self) -> None:
        if not STATE.is_initialised:
            empty_state(
                icon="folder_off",
                title="Nog geen project",
                message="Kies eerst een project voordat je resultaten bekijkt.",
                action_label="Project opzetten",
                on_action=lambda: ui.navigate.to("/wizard"),
            )
        else:
            empty_state(
                icon="insights",
                title="Nog geen resultaten",
                message="Start een voorspelling. Daarna zie je hier per opleiding wat je "
                "kunt verwachten.",
                action_label="Naar Uitvoeren",
                on_action=lambda: ui.navigate.to("/run"),
            )


def _render_demo_next_steps() -> None:
    """Vervolgstappen na de demo (#355)."""
    # Pas hier importeren: deze pagina's worden naast deze module geregistreerd.
    from gui.pages import run as run_page

    def _running_year() -> None:
        run_page.prefill(years=[_NEXT_YEAR], weeks=_NEXT_WEEKS)
        ui.navigate.to("/run")

    steps = [
        (
            "sports_esports",
            "Versla het model",
            "Schat zelf hoeveel studenten er beginnen en kijk of je dichterbij zit dan het "
            "model.",
            "Speel een ronde",
            lambda: ui.navigate.to("/spel"),
        ),
        (
            "update",
            "Voorspel een jaar dat nog loopt",
            f"Van {demo.DEMO_YEAR} weten we de uitkomst al. Op Uitvoeren staat "
            f"{_NEXT_YEAR} klaar: dan is de werkelijke instroom nog onbekend.",
            "Naar Uitvoeren",
            _running_year,
        ),
        (
            "filter_alt",
            "Kies andere opleidingen",
            "De demo toont alleen masters met studenten van buiten de EER. Bij Configuratie "
            "kun je dat filter aanpassen.",
            "Naar Configuratie",
            lambda: ui.navigate.to("/config"),
        ),
        (
            "folder_open",
            "Gebruik je eigen data",
            "Zet een eigen project op met je telbestanden en oktober-bestand.",
            "Project opzetten",
            lambda: confirm_close_project("/wizard"),
        ),
    ]
    with ui.card().classes("w-full"):
        ui.label("De demo is klaar. Wat kun je nu doen?").classes("text-lg font-semibold")
        with ui.row().classes("w-full gap-4 items-stretch"):
            for icon, title, text, action, handler in steps:
                with ui.column().classes("flex-1 gap-1 min-w-[220px]"):
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        ui.icon(icon).classes("text-xl").style(f"color: {ACCENT}")
                        ui.label(title).classes("text-sm font-semibold")
                    ui.label(text).classes("text-sm grow").style(f"color:{MUTED}")
                    ui.button(action, on_click=handler).props("outline dense")


def _key(row: dict) -> tuple[str, str, str]:
    """Sleutel van een opleiding, gelijk over alle voorspelweken."""
    return (row["opleiding"], row["herkomst"], row["examentype"])


def _round_up(value: float) -> int:
    """Rond een as-maximum naar boven af op een rustig getal."""
    step = 20 if value < 100 else 50 if value < 500 else 100 if value < 1000 else 500
    return int(-(-value // step) * step)


def _fact(label: str, value: str) -> ui.label:
    with ui.row().classes("items-baseline gap-2 no-wrap"):
        ui.label(label).style(f"color:{MUTED}")
        element = ui.label(value).classes("font-semibold sp-num")
    return element


def _actual_text(point: dict) -> str:
    """Vergelijk het totaal met de werkelijke instroom, als die bekend is."""
    actual, predicted = point["werkelijk"], point["voorspelling"]
    if actual is None or predicted is None:
        return "studenten, werkelijke instroom nog niet bekend"
    text = f"studenten, werkelijk {results_io.format_count(actual)}"
    if not actual:
        return text
    difference = (predicted - actual) / actual
    if abs(difference) < 0.0005:
        return f"{text} (gelijk)"
    side = "te hoog" if difference > 0 else "te laag"
    return f"{text} ({results_io.format_percentage(abs(difference), 1)} {side})"


def _label_bar_html(rows: list[dict]) -> str:
    """Balk met het aantal opleidingen per betrouwbaarheidslabel."""
    counts = {name: sum(r.get("betrouwbaarheid") == name for r in rows) for name in _LABELS}
    if not any(counts.values()):
        return ""
    bar = "".join(
        f'<div style="flex:{n} 1 0; background:{theme.LABEL_COLORS[name]};'
        'transition:flex-grow .9s ease-in-out"></div>'
        for name, n in counts.items()
    )
    key = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:8px">{pill_html(name)}'
        f'<b class="sp-num" style="font-size:20px">{n}</b></span>'
        for name, n in counts.items()
    )
    return (
        '<div style="font-weight:600;font-size:14px;margin-bottom:8px">'
        "Hoe betrouwbaar zijn de prognoses per opleiding?</div>"
        '<div style="display:flex;gap:2px;height:14px;border-radius:7px;overflow:hidden">'
        f"{bar}</div>"
        f'<div style="display:flex;flex-wrap:wrap;gap:8px 28px;margin-top:10px">{key}</div>'
    )


def _chart_key_html(has_actuals: bool) -> str:
    """Legenda bij de grafiek per opleiding."""
    dot = f'<i style="width:11px;height:11px;border-radius:50%;background:{ACCENT}"></i>'
    diamond = (
        '<i style="width:10px;height:10px;transform:rotate(45deg);'
        f'background:{theme.ACTUAL}"></i>'
    )
    band = "".join(
        f'<i style="width:12px;height:11px;background:{theme.LABEL_COLORS[name]};opacity:.45"></i>'
        for name in _LABELS
    )
    items = [f"{dot}prognose"]
    if has_actuals:
        items.append(f"{diamond}werkelijk")
    items.append(f'<span style="display:flex">{band}</span>marge, in de kleur van het label')
    return (
        '<div style="display:flex;flex-wrap:wrap;gap:4px 18px;font-size:12px">'
        + "".join(
            f'<span style="display:inline-flex;align-items:center;gap:7px">{item}</span>'
            for item in items
        )
        + "</div>"
    )


class _ResultsView:
    """Rendert het resultatenoverzicht voor een gekozen outputbestand."""

    def __init__(self, files: list[tuple[str, str]]) -> None:
        self._files = files
        self._path = files[0][1]
        #: Gekozen tabelfilters; blijven staan bij een ander jaar of andere week.
        self._filters: dict[str, str | None] = {}
        self._build()

    @property
    def _is_current(self) -> bool:
        """True als deze uitvoer bij het open project hoort."""
        return STATE.output_dir is not None and os.path.realpath(
            os.path.dirname(self._path)
        ) == os.path.realpath(STATE.output_dir)

    def _build(self) -> None:
        if len(self._files) > 1:
            ui.select(
                {path: label for label, path in self._files},
                value=self._path,
                label="Studenten",
                on_change=self._on_file_change,
            ).props("outlined dense bg-color=white").classes("w-full max-w-md")

        # Het overzicht rendert in een eigen container zodat een andere bestands-
        # keuze in-place kan herladen zonder de pagina (en de selectie) te resetten.
        self._body = ui.column().classes("w-full")
        self._render_body()

    def _display_path(self) -> str:
        """Pad om te tonen: gehost alleen de bestandsnaam (geen serverpaden)."""
        return os.path.basename(self._path) if hosting.is_hosted() else self._path

    def _render_body(self) -> None:
        self._body.clear()
        with self._body:
            try:
                self._results = project_results.load(self._path)
            except Exception as exc:  # noqa: BLE001 — elk onleesbaar bestand (ook BadZipFile)
                # Een kapot of half geschreven bestand mag de pagina nooit laten
                # crashen; toon wat er mis is en laat de rest bruikbaar (#322).
                error_banner(
                    "Het resultaatbestand kon niet worden gelezen.",
                    f"Bestand: {self._display_path()}. Details: {exc}",
                )
                return

            self._config, self._params = self._results.config, self._results.params
            self._moments = self._results.moments
            self._df = self._results.df
            if self._moments:
                self._year = max(self._moments)
                self._week = self._moments[self._year][-1]
            self._content = ui.column().classes("w-full gap-4")
            self._render_content()
            self._render_dashboards()
            self._render_download_button()

    # --- Voorspeld jaar en week -----------------------------------------------

    def _load_year(self) -> None:
        """Reken alle weken van het gekozen jaar één keer uit.

        Zo hoeft een andere week alleen cijfers te wisselen: de schuif loopt
        soepel en de grafieken bewegen mee.
        """
        if self._moments:
            self._weeks = self._moments[self._year]
            self._frames = {
                week: results_io.select_moment(self._df, self._year, week)
                for week in self._weeks
            }
        else:
            self._weeks = [0]
            self._week = 0
            self._frames = {0: self._df}
        self._by_week = {
            week: results_io.programme_rows(frame, self._results.intake)
            for week, frame in self._frames.items()
        }
        self._season = [results_io.totals(self._by_week[w]) for w in self._weeks]
        # Vaste volgorde (grootste eerst), zodat rijen niet verspringen per week.
        self._size = {
            _key(r): r["werkelijk"] if r["werkelijk"] is not None else r["voorspelling"] or 0
            for r in self._by_week[self._weeks[-1]]
        }

    def _on_year_change(self, e) -> None:
        self._year = e.value
        weeks = self._moments[self._year]
        self._week = self._week if self._week in weeks else weeks[-1]
        self._render_content()

    def _render_content(self) -> None:
        """Bouw de pagina voor het gekozen jaar; de week wisselt daarna in place."""
        self._load_year()
        self._content.clear()
        with self._content:
            self._render_summary()
            self._render_evidence()
            self._render_programmes()
        self._show_week()

    def _go_to_week(self, week: int) -> None:
        self._week = week
        self._show_week()

    # --- Samenvatting ---------------------------------------------------------

    def _render_summary(self) -> None:
        """Eén groot getal, de labels en het verloop over het seizoen."""
        many = len(self._weeks) > 1
        with ui.card().classes("w-full gap-5"):
            with ui.row().classes("w-full items-stretch gap-x-10 gap-y-6"):
                with ui.column().classes("gap-1 flex-1 min-w-[260px] sp-t-total"):
                    with ui.row().classes("items-center gap-3"):
                        ui.label("Totale voorspelling").classes("font-semibold")
                        self._moment_label = ui.label("").classes("text-sm").style(
                            f"color:{MUTED}"
                        )
                    self._total_label = ui.label("").classes("sp-num").style(
                        f"font-size:72px; line-height:1.05; font-weight:700; color:{ACCENT}"
                    )
                    self._actual_label = ui.label("").classes("text-base")
                    self._margin_label = ui.label("").classes("text-sm").style(
                        f"color:{MUTED}"
                    )
                    self._margin_label.tooltip(
                        "De mediaan over alle opleidingen. Bij het totaal staat geen marge: "
                        "de marges gelden per opleiding en zijn niet op te tellen."
                    )
                with ui.column().classes("gap-2 flex-1 min-w-[300px]"):
                    if len(self._moments) > 1:
                        ui.select(
                            sorted(self._moments, reverse=True),
                            value=self._year,
                            label="Collegejaar",
                            on_change=self._on_year_change,
                        ).props("outlined dense").classes("w-40 self-end")
                    self._season_chart = None
                    if many:
                        ui.label("Totale voorspelling per week").classes(
                            "text-sm font-semibold"
                        )
                        self._season_chart = ui.echart(
                            charts.season(self._weeks, self._season, 0)
                        ).classes("w-full h-52")
                    else:
                        self._render_facts()
            if many:
                self._render_week_slider()
            self._label_bar = ui.html("").classes("w-full sp-t-labels")
            if many:
                self._render_facts()

    def _render_facts(self) -> None:
        """Bijzaken op één regel: aantal opleidingen, tijdstip en de rondleiding."""
        df = self._frames[self._week]
        n_programmes = df[results_io.PROGRAMME_COL].nunique()
        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(self._path))
        with ui.row().classes("items-center gap-x-8 gap-y-2 text-sm"):
            _fact("Opleidingen", str(n_programmes))
            _fact("Gemaakt op", mtime.strftime("%d-%m om %H:%M"))
            ui.button("Rondleiding", icon="tour", on_click=lambda: tour.start(_TOUR)).props(
                "flat dense"
            ).classes("-my-1 sp-no-print")

    def _render_week_slider(self) -> None:
        """Schuif langs de voorspelweken, met een knop om het seizoen af te spelen."""
        last = len(self._weeks) - 1
        step = max(1, -(-len(self._weeks) // 14))
        with ui.row().classes("w-full items-center gap-5 no-wrap px-4 pt-3 pb-6 sp-t-week").style(
            f"background:{theme.TINT_BLUE}; border-radius:18px;"
        ):
            self._play_button = (
                ui.button(icon="play_arrow", on_click=self._toggle_play)
                .props('round unelevated size=16px aria-label="Speel het seizoen af"')
                .classes("mt-3")
            )
            with ui.column().classes("grow gap-0 pr-3 min-w-0"):
                with ui.row().classes("w-full items-baseline justify-between"):
                    self._week_label = ui.label("").classes("font-bold text-lg")
                    ui.label("Speel het seizoen af").classes("text-sm gt-xs")
                self._slider = (
                    ui.slider(
                        min=0,
                        max=last,
                        step=1,
                        value=self._weeks.index(self._week),
                        on_change=self._on_slide,
                    )
                    .props('markers snap aria-label="Voorspelweek"')
                    .classes("w-full")
                )
                self._slider.props["marker-labels"] = [
                    {"value": i, "label": str(w)}
                    for i, w in enumerate(self._weeks)
                    if i % step == 0
                ]
        self._timer = ui.timer(_PLAY_INTERVAL_S, self._next_week, active=False)

    def _on_slide(self, e) -> None:
        week = self._weeks[int(e.value)]
        if week != self._week:
            self._go_to_week(week)

    def _toggle_play(self) -> None:
        if self._timer.active:
            self._stop_playing()
            return
        if self._slider.value >= len(self._weeks) - 1:
            self._slider.set_value(0)
        self._play_button.props('icon=pause aria-label="Pauzeer"')
        self._timer.activate()

    def _stop_playing(self) -> None:
        self._timer.deactivate()
        self._play_button.props('icon=play_arrow aria-label="Speel het seizoen af"')

    def _next_week(self) -> None:
        position = int(self._slider.value) + 1
        if position < len(self._weeks):
            self._slider.set_value(position)
        if position >= len(self._weeks) - 1:
            self._stop_playing()

    def _show_week(self) -> None:
        """Zet alle cijfers en grafieken op de gekozen week."""
        rows = self._by_week[self._week]
        index = self._weeks.index(self._week)
        point = self._season[index]
        if self._moments:
            self._moment_label.set_text(f"{self._year} · wk {self._week}")
        self._total_label.set_text(results_io.format_count(point["voorspelling"]))
        self._actual_label.set_text(_actual_text(point))
        margin = results_io.typical_margin(rows)
        self._margin_label.set_visibility(margin is not None)
        if margin is not None:
            self._margin_label.set_text(
                "Marge bij een doorsnee opleiding: "
                f"{results_io.format_percentage(margin)} van de prognose"
            )
        self._label_bar.set_content(_label_bar_html(rows))
        if self._season_chart is not None:
            self._week_label.set_text(f"Week {self._week}")
            self._season_chart.options.update(
                charts.season(self._weeks, self._season, index)
            )
            self._season_chart.update()
        self._show_evidence(rows)
        self._records = rows
        self._apply_filters()

    def _render_dashboards(self) -> None:
        """Knoppen naar de interactieve dashboards van deze run (#322)."""
        if not self._is_current:
            return  # eerder project: de dashboards horen bij een andere map
        links = results_io.dashboard_links(os.path.dirname(self._path))
        with ui.card().classes("w-full"):
            ui.label("Dashboards om te delen").classes("text-lg font-semibold")
            if not links:
                ui.label(
                    "Bij deze voorspelling zijn geen dashboards gemaakt. Start hem opnieuw "
                    "bij Uitvoeren, dan komen ze erbij."
                ).classes("text-sm").style(f"color:{MUTED}")
                return
            week = (
                f" Bij meerdere weken gaat het over week {self._weeks[-1]}."
                if len(self._weeks) > 1
                else ""
            )
            ui.label(
                "Losse webpagina's die ook zonder deze tool werken. Ze openen in een nieuw "
                f"tabblad en zitten in de download.{week}"
            ).classes("text-sm").style(f"color:{MUTED}")
            with ui.row().classes("gap-2 flex-wrap"):
                for label, rel in links:
                    # Een echte link: navigate.to(new_tab=True) kan door een
                    # pop-upblokker worden tegengehouden.
                    with ui.link(target=f"/project-dashboards/{rel}", new_tab=True).classes(
                        "sp-linkbtn"
                    ):
                        ui.icon("open_in_new")
                        ui.label(label)

    def _on_file_change(self, e) -> None:
        # Herlaad het overzicht voor het gekozen bestand, mét behoud van de keuze.
        self._path = e.value
        self._render_body()

    # --- Bewijs: beter dan vorig jaar aanhouden? ------------------------------

    def _render_evidence(self) -> None:
        """Fout van het model naast die van *evenveel als vorig jaar*."""
        self._evidence_bars = None
        errors = [
            (week, results_io.error_share(rows), results_io.error_share(rows, "vorig_jaar"))
            for week, rows in self._by_week.items()
        ]
        known = [e for e in errors if None not in e]
        if not known:
            return  # de uitkomst of het vorige jaar is nog niet bekend
        with ui.card().classes("w-full gap-4"):
            with ui.column().classes("gap-0"):
                ui.label("Is het model beter dan vorig jaar aanhouden?").classes(
                    "text-lg font-semibold"
                )
                wins = sum(model < naive for _week, model, naive in known)
                if len(known) > 1:
                    ui.label(
                        f"In {wins} van de {len(known)} weken zat het model dichterbij dan "
                        "wanneer je aanneemt dat er evenveel studenten komen als vorig jaar."
                    ).classes("text-sm").style(f"color:{MUTED}")
            with ui.row().classes("w-full items-center gap-x-10 gap-y-5"):
                with ui.column().classes("flex-1 min-w-[280px] gap-3"):
                    self._evidence_title = ui.label("").classes("font-semibold")
                    self._evidence_bars = ui.html("").classes("w-full")
                if len(known) > 1:
                    ui.echart(
                        charts.evidence(
                            [e[0] for e in known], [e[1] for e in known], [e[2] for e in known]
                        )
                    ).classes("flex-1 min-w-[300px] h-56")
            evidence.explanation()

    def _show_evidence(self, rows: list[dict]) -> None:
        """Zet de vergelijking op de gekozen week."""
        if self._evidence_bars is None:
            return
        model = results_io.error_share(rows)
        naive = results_io.error_share(rows, "vorig_jaar")
        if model is None or naive is None:
            self._evidence_title.set_text(f"Week {self._week}: niet te vergelijken.")
            self._evidence_bars.set_content("")
            return
        self._evidence_title.set_text(f"Week {self._week}. {evidence.verdict(model, naive)}")
        self._evidence_bars.set_content(evidence.bars_html(model, naive))

    # --- Opleidingentabel -----------------------------------------------------

    def _render_programmes(self) -> None:
        """Filters, grafiek en tabel; alle drie over dezelfde selectie."""
        records = self._by_week[self._week]
        has_actuals = any(r.get("werkelijk") is not None for r in records)
        with ui.card().classes("w-full gap-4 sp-t-programmes"):
            with ui.column().classes("gap-0"):
                ui.label("Per opleiding").classes("text-lg font-semibold")
                ui.label(
                    "Klik op een opleiding voor de toelichting en het aanmeldverloop."
                ).classes("text-sm").style(f"color:{MUTED}")
            if not has_actuals:
                # Voor een prognosejaar bestaat de werkelijke instroom nog niet;
                # zonder uitleg lijken de lege kolommen een fout (#322).
                with ui.row().classes("items-start gap-2 no-wrap"):
                    ui.icon("info").classes("flex-none mt-0.5").style(f"color:{ACCENT}")
                    ui.label(
                        "Hoeveel studenten er echt beginnen, weten we voor dit jaar nog niet. "
                        "Zodra je oktober-bestand dit jaar bevat, zie je hier ook hoe ver de "
                        "prognose ernaast zat."
                    ).classes("text-sm")
            self._render_table_filters()
            self._render_chart(has_actuals)
            self._render_missing_note(self._frames[self._week])
            self._render_legend()
            self._render_table(has_actuals)

    def _render_chart(self, has_actuals: bool) -> None:
        """Marge, prognose en werkelijke instroom van de grootste opleidingen."""
        with ui.row().classes("w-full items-center justify-between gap-x-6 gap-y-1"):
            self._chart_title = ui.label("").classes("text-sm font-semibold")
            ui.html(_chart_key_html(has_actuals))
        self._chart_rows: list[dict] = []
        self._chart = ui.echart(
            charts.programmes([]), on_point_click=self._on_chart_click
        ).classes("w-full")

    def _update_chart(self, rows: list[dict]) -> None:
        ordered = sorted(rows, key=lambda r: -self._size.get(_key(r), 0))
        self._chart_rows = ordered[:_CHART_ROWS]
        shown = {_key(r) for r in self._chart_rows}
        # Bovenkant van de as over alle weken: zo beweegt de marge, niet de as.
        x_max = max(
            (
                r.get(field) or 0
                for week_rows in self._by_week.values()
                for r in week_rows
                if _key(r) in shown
                for field in ("bovengrens", "voorspelling", "werkelijk")
            ),
            default=0,
        )
        self._chart.options.update(charts.programmes(self._chart_rows, _round_up(x_max)))
        self._chart.style(f"height:{44 + 34 * max(len(self._chart_rows), 1)}px")
        self._chart.set_visibility(bool(self._chart_rows))
        self._chart.update()
        n = len(self._chart_rows)
        self._chart_title.set_text(
            f"De {n} grootste van {len(rows)} in deze selectie"
            if len(rows) > n
            else "Alle opleidingen in deze selectie"
        )

    async def _on_chart_click(self, e) -> None:
        # Punten hebben de rij als y-waarde, balken als volgnummer.
        index = e.value[1] if isinstance(e.value, list) else e.data_index
        if 0 <= index < len(self._chart_rows):
            await self._show_detail(self._chart_rows[index])

    def _render_table(self, has_actuals: bool) -> None:
        columns = [
            {
                "name": "opleiding",
                "label": "Opleiding",
                "field": "naam",
                "align": "left",
                "sortable": True,
            },
            {
                "name": "herkomst",
                "label": "Herkomst",
                "field": "herkomst",
                "sortable": True,
            },
            {
                "name": "examentype",
                "label": "Examentype",
                "field": "examentype",
                "sortable": True,
            },
            {
                "name": "voorspelling",
                "label": "Voorspelling",
                "field": "voorspelling",
                "sortable": True,
            },
            {"name": "interval", "label": "Marge", "field": "ondergrens"},
            {
                "name": "betrouwbaarheid",
                "label": "Betrouwbaarheid",
                "field": "betrouwbaarheid",
                "sortable": True,
            },
        ]
        if has_actuals:
            columns += [
                {"name": "werkelijk", "label": "Werkelijk", "field": "werkelijk", "sortable": True},
                {"name": "afwijking", "label": "Ernaast", "field": "afwijking", "sortable": True},
                {"name": "mape", "label": "Ernaast %", "field": "mape", "sortable": True},
            ]
        table = ui.table(
            columns=columns,
            rows=[],
            row_key="id",
            pagination=15,
        ).classes("w-full sp-clickable sp-programmes")
        # dense: anders vallen Werkelijk, Afwijking en MAPE buiten beeld.
        table.props(
            'dense wrap-cells rows-per-page-label="Rijen per pagina" '
            'no-data-label="Geen opleidingen gevonden. Pas je zoekopdracht of '
            'filters aan."'
        )
        table.props[":pagination-label"] = "(from, to, total) => `${from}–${to} van ${total}`"
        # Kleurgecodeerde MAPE-cel.
        table.add_slot(
            "body-cell-mape",
            r"""
            <q-td :props="props">
                <span :class="'sp-pill ' + props.row.kleur">{{ props.value === null ? '—' : (props.value*100).toFixed(1).replace('.', ',')+'%' }}</span>
            </q-td>
            """,
        )
        table.add_slot(
            "body-cell-interval",
            r"""
            <q-td :props="props" style="white-space: nowrap">
                {{ props.row.ondergrens === null ? '—' : props.row.ondergrens + '–' + props.row.bovengrens }}
            </q-td>
            """,
        )
        table.add_slot(
            "body-cell-betrouwbaarheid",
            r"""
            <q-td :props="props">
                <span v-if="props.value" :class="'sp-pill ' + props.value">{{ props.value }}</span>
            </q-td>
            """,
        )
        table.on("rowClick", self._on_row_click)
        self._table = table

    def _render_missing_note(self, df) -> None:
        """Meld combinaties zonder voorspelling; die tellen niet mee in het totaal."""
        n = results_io.count_without_prediction(df)
        if n:
            ui.label(
                f"Voor {n} {'combinatie' if n == 1 else 'combinaties'} van opleiding, "
                "herkomst en examentype is geen voorspelling gemaakt. Die staan niet in "
                "de tabel en tellen niet mee in het totaal."
            ).classes("text-sm")

    def _render_legend(self) -> None:
        """Uitleg bij het label, de marge en de fout (#355)."""
        with ui.expansion("Hoe lees je de marge, het label en de fout?", icon="help").props(
            "dense"
        ).classes("w-full"):
            with ui.column().classes("gap-2 py-1"):
                for label, meaning in results_io.label_legend(self._params):
                    with ui.row().classes("items-start gap-2 no-wrap"):
                        ui.html(pill_html(label)).classes("w-20 flex-none")
                        ui.label(meaning).classes("text-sm")
                level = results_io.format_percentage(self._params.confidence_level)
                self._legend_line(
                    "Marge",
                    "Het model is zo ingesteld dat de werkelijke instroom in "
                    f"{level} van de gevallen binnen de marge valt. Hoe breder, hoe onzekerder.",
                )
                good = results_io.format_percentage(results_io.MAPE_GOOD_MAX)
                medium = results_io.format_percentage(results_io.MAPE_MEDIUM_MAX)
                self._legend_line(
                    "Ernaast",
                    "Hoeveel procent de prognose van de werkelijke instroom afweek (MAPE). "
                    f"Groen: minder dan {good}. Oranje: {good} tot {medium}. Rood: "
                    f"{medium} of meer. Bij kleine opleidingen telt één student al "
                    "zwaar mee.",
                )
                ui.label(
                    "Het label zegt vooraf hoe zeker de prognose is. De fout zegt achteraf hoe "
                    "goed hij was. De kleuren kunnen dus verschillen."
                ).classes("text-sm")

    @staticmethod
    def _legend_line(term: str, meaning: str) -> None:
        with ui.row().classes("items-start gap-2 no-wrap"):
            ui.label(term).classes("w-20 flex-none text-sm font-semibold")
            ui.label(meaning).classes("text-sm")

    # --- Zoeken en filteren ---------------------------------------------------

    def _render_table_filters(self) -> None:
        """Zoekveld en filters boven de tabel, met een totaal van de selectie."""
        fields = [
            ("herkomst", "Herkomst"),
            ("examentype", "Examentype"),
            ("betrouwbaarheid", "Betrouwbaarheid"),
        ]
        with ui.row().classes("w-full items-center gap-3"):
            ui.input(
                "Zoek opleiding",
                value=self._filters.get("search") or "",
                on_change=lambda e: self._set_filter("search", e.value),
            ).props(
                'outlined dense clearable debounce=250 placeholder="Naam of code"'
            ).classes(
                "grow min-w-[200px]"
            )
            for key, label in fields:
                # Over alle weken: labels die nu niet voorkomen, kunnen dat later wel.
                present = {
                    r[key] for rows in self._by_week.values() for r in rows if r.get(key)
                }
                options = (
                    [name for name in _LABELS if name in present]
                    if key == "betrouwbaarheid"
                    else sorted(present)
                )
                # Bestaat de keuze niet in dit jaar of deze week, laat hem dan los.
                if self._filters.get(key) not in options:
                    self._filters[key] = None
                ui.select(
                    options,
                    value=self._filters[key],
                    label=label,
                    clearable=True,
                    on_change=lambda e, key=key: self._set_filter(key, e.value),
                ).props("outlined dense").classes("w-44")
        self._selection_label = ui.label("").classes("text-sm -mt-2").style(
            f"color:{MUTED}"
        )

    def _set_filter(self, key: str, value: str | None) -> None:
        self._filters[key] = value
        self._apply_filters()

    def _apply_filters(self) -> None:
        rows = results_io.filter_records(self._records, **self._filters)
        self._table.rows = rows
        self._update_chart(rows)
        totals = results_io.totals(rows)
        text = (
            f"{len(rows)} van {len(self._records)} rijen · voorspelling "
            f"{results_io.format_count(totals['voorspelling'])}"
        )
        if totals["werkelijk"] is not None:
            text += f" · werkelijk {results_io.format_count(totals['werkelijk'])}"
        self._selection_label.set_text(text)

    async def _on_row_click(self, e) -> None:
        # e.args = [evt, row, index]
        row = e.args[1] if len(e.args) > 1 else None
        if not row:
            return
        await self._show_detail(row)

    async def _show_detail(self, row) -> None:
        """Zijpaneel met prognose, marge, toelichting en aanmeldverloop."""
        with (
            ui.dialog().props("position=right full-height") as dialog,
            ui.card()
            .classes("gap-3 sp-panel")
            .style(
                "width:min(560px, 100%); max-width:100%; max-height:100vh; height:100%;"
                "border-radius:24px 0 0 24px; overflow-y:auto; flex-wrap:nowrap;"
            ),
        ):
            with ui.row().classes("w-full items-start justify-between no-wrap"):
                with ui.column().classes("gap-0"):
                    ui.label(row.get("naam") or row["opleiding"]).classes(
                        "text-xl font-bold leading-tight"
                    )
                    moment = (
                        f" · {row['jaar']}, week {row['week']}"
                        if row.get("jaar") is not None and row.get("week") is not None
                        else ""
                    )
                    ui.label(f"{row['herkomst']} · {row['examentype']}{moment}").classes(
                        "text-sm"
                    ).style(f"color:{MUTED}")
                ui.button(icon="close", on_click=dialog.close).props(
                    'flat round dense color=dark aria-label="Sluiten"'
                ).classes("sp-panel-close")
            with ui.row().classes("items-end gap-x-8 gap-y-2"):
                self._detail_number("Prognose", row.get("voorspelling"), theme.NPULS_BLUE)
                if row.get("werkelijk") is not None:
                    self._detail_number("Werkelijk", row["werkelijk"], theme.INK)
                if row.get("ondergrens") is not None:
                    with ui.column().classes("gap-0"):
                        ui.label("Marge").classes("text-sm").style(f"color:{MUTED}")
                        ui.label(
                            f"{row['ondergrens']:.0f}–{row['bovengrens']:.0f}"
                        ).classes("text-2xl font-semibold sp-num")
            with ui.row().classes("items-center gap-3"):
                if row.get("betrouwbaarheid") in _LABELS:
                    ui.html(pill_html(row["betrouwbaarheid"]))
                if row.get("mape") is not None:
                    ui.label(
                        f"{results_io.format_percentage(row['mape'], 1)} ernaast"
                    ).classes("text-sm")
            if row.get("betrouwbaarheid"):
                ui.label(results_io.label_explanation(row, self._params)).classes("text-sm")
            self._render_what_if(row)
            self._render_detail_season(row)
            ui.label("Aanmeldverloop").classes("font-semibold mt-3")
            curve_slot = ui.column().classes("w-full gap-1")
            with curve_slot:
                ui.spinner(size="md")
            if self._is_current:
                query = urlencode({"bestand": os.path.basename(self._path), "id": row["id"]})
                with ui.link(target=f"/a4?{query}", new_tab=True).classes("sp-linkbtn mt-2"):
                    ui.icon("print")
                    ui.label("Maak hier één A4 van")

        def _closed() -> None:
            dialog.delete()
            ui.run_javascript("if (history.state?.spPanel) history.back()")

        dialog.on("hide", _closed)
        dialog.open()
        # Terug in de browser sluit het paneel, in plaats van de pagina te verlaten.
        ui.run_javascript(
            # Anders zet de browser bij het teruggaan de scrollpositie van tijdens het
            # paneel terug (bovenaan), en ben je je plek in de tabel kwijt.
            "history.scrollRestoration = 'manual';"
            "history.pushState({spPanel: 1}, '');"
            "addEventListener('popstate', () => {"
            " document.querySelector('.sp-panel-close')?.click();"
            " setTimeout(() => { history.scrollRestoration = 'auto'; }, 1000);"
            "}, {once: true})"
        )
        await self._fill_curve(curve_slot, row)

    @staticmethod
    def _detail_number(label: str, value: float | None, color: str) -> None:
        with ui.column().classes("gap-0"):
            ui.label(label).classes("text-sm").style(f"color:{MUTED}")
            ui.label(results_io.format_count(value)).classes(
                "text-5xl font-bold sp-num"
            ).style(f"color:{color}")

    @staticmethod
    def _render_what_if(row: dict) -> None:
        """Schuif: wat wordt de prognose bij meer of minder aanmeldingen?"""
        if not results_io.what_if(row, 0) or not row["pijplijn"]:
            return  # uitvoer van een oudere versie, of nog geen aanmeldingen
        with ui.column().classes("w-full gap-1 px-5 py-4 mt-1").style(
            f"background:{theme.TINT_BLUE}; border-radius:18px"
        ):
            ui.label("Wat als er meer of minder aanmeldingen zijn?").classes("font-semibold")
            answer = ui.label("").classes("text-sm").props("role=status")
            slider = ui.slider(min=-50, max=50, step=5, value=0).props(
                'snap markers=25 aria-label="Verandering in aanmeldingen, in procenten"'
            )
            share = results_io.format_percentage(row["gewicht"])
            ui.label(
                "Op dit moment rekent het model alleen met de aanmeldingen."
                if share == "100%"
                else f"Op dit moment tellen de aanmeldingen voor {share} mee in de prognose. "
                "De rest komt van de instroom in eerdere jaren."
            ).classes("text-xs")
            ui.label("Een maximum door een numerus fixus telt hier niet mee.").classes("text-xs")

        def _update() -> None:
            change = int(slider.value)
            value = results_io.format_count(results_io.what_if(row, change / 100))
            if change == 0:
                answer.set_text(f"Met de aanmeldingen van nu: {value} studenten.")
                return
            side = "meer" if change > 0 else "minder"
            answer.set_text(f"{abs(change)}% {side} aanmeldingen: ongeveer {value} studenten.")

        slider.on_value_change(lambda _e: _update())
        _update()

    def _render_detail_season(self, row: dict) -> None:
        """Prognose en marge van deze opleiding per voorspelweek."""
        weeks, points = [], []
        for week in self._weeks:
            match = next((r for r in self._by_week[week] if _key(r) == _key(row)), None)
            if match is not None and match["voorspelling"] is not None:
                weeks.append(week)
                points.append(match)
        if len(weeks) < 2 or row["week"] not in weeks:
            return
        ui.label("Prognose en marge per week").classes("font-semibold mt-3")
        ui.echart(
            charts.season(
                weeks, points, weeks.index(row["week"]), height_hint="Prognose"
            )
        ).classes("w-full h-52")

    async def _fill_curve(self, slot: ui.column, row: dict) -> None:
        """Laad het aanmeldverloop buiten de event loop en teken het in ``slot``."""
        try:
            curve = await run.io_bound(
                applicant_curve.curve_for_output,
                os.path.dirname(self._path),
                self._config,
                row,
            )
        except Exception:  # noqa: BLE001 — het verloop is een extra, nooit een blokkade
            logger.exception("Aanmeldverloop niet te laden")
            curve = None
        if slot.is_deleted:
            return  # het venster is intussen gesloten
        slot.clear()
        with slot:
            if curve is None:
                ui.label(
                    "Het aanmeldverloop is niet beschikbaar: de aanmeldingen van deze "
                    "opleiding staan niet in dit project."
                ).classes("text-sm")
                return
            ui.echart(charts.applicants(curve, row["jaar"], row["week"])).classes(
                "w-full h-64"
            )
            ui.label(
                "Gewogen vooraanmelders plus inschrijvingen per week. De stippellijn is de "
                "voorspelweek; wat erna komt, kende het model nog niet."
            ).classes("text-xs")

    # --- Downloaden -----------------------------------------------------------

    def _render_download_button(self) -> None:
        ui.button(
            "Download uitkomsten",
            icon="download",
            on_click=self._download_outputs,
        ).props("outline").tooltip(
            "Alle uitvoer van dit project als zip: Excel-bestanden en dashboards"
        )

    async def _download_outputs(self) -> None:
        """Download de uitvoer als zip, gehost (#350) en lokaal (#355)."""
        output_dir = os.path.dirname(self._path)
        # Gehost alleen uit de eigen opslagplek. Lokaal is er geen opslagplek
        # (root is None) en komt het pad uit de eigen runs op deze computer.
        if hosting.is_hosted():
            root = STATE.root
            if root is None or not hosting.is_within(output_dir, root):
                ui.notify("Deze uitvoer hoort niet bij jouw projecten.", type="negative")
                return
        project = os.path.basename(applicant_curve.project_dir_of(output_dir))
        try:
            content = await run.io_bound(results_io.zip_output_dir, output_dir)
        except OSError as exc:
            logger.warning("Uitkomsten niet te lezen: %s", exc)
            ui.notify(
                "De uitkomsten konden niet worden gelezen. Sluit de bestanden in Excel "
                "en probeer het opnieuw.",
                type="negative",
            )
            return
        ui.download.content(content, f"{project}-uitkomsten.zip")
