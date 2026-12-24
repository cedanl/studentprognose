"""Resultatenoverzicht (#269).

Toont na een run een gelikt overzicht: KPI-tiles, een op afwijking gesorteerde
opleidingentabel met kleurcodering, zoeken en filters (klikbaar voor een
detailvenster met toelichting en aanmeldverloop), een model-vergelijking en een
audittrail-diff met de vorige run. Bij meerdere voorspelde jaren of weken toont de
pagina er steeds één, zodat tegels, tabel en totalen bij elkaar horen (#355).
"""

from __future__ import annotations

import datetime
import logging
import os

import plotly.graph_objects as go
from nicegui import run, ui

from gui import applicant_curve, config_io, hosting, nav, results_io, run_history
from gui.components.layout import page_shell
from gui.components.states import empty_state, error_banner, section_title
from gui.state import STATE
from gui.theme import ACCENT, INFO, NEGATIVE, POSITIVE, WARNING
from studentprognose.config import get_final_academic_week
from studentprognose.models.cwf import CWFParams

#: CWF-label → Quasar-kleur.
_LABEL_COLOR = {"Groen": "positive", "Oranje": "warning", "Rood": "negative"}

#: Latere week die na de demo naast de demoweek op Uitvoeren klaarstaat.
_LATER_WEEK = "20"

logger = logging.getLogger(__name__)

_BUCKET_COLOR = {
    "positive": POSITIVE,
    "warning": WARNING,
    "negative": NEGATIVE,
    "grey": "#9e9e9e",
}


def create() -> None:
    """Registreer de route ``/output``."""
    nav.register_route("/output")

    @ui.page("/output")
    def output_page() -> None:
        with page_shell(active="/output", title="Resultaten"):
            section_title("Resultaten", "Overzicht van de laatste voorspelling.")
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
            name = os.path.basename(STATE.project_dir or "huidig")
            options[STATE.output_dir] = f"Huidige run — {name}"
        for entry in history:
            options[entry.output_dir] = entry.label

        if not options:
            self._show_empty()
            return

        first_dir = next(iter(options))
        self._current_output_dir = STATE.output_dir if STATE.is_initialised else None

        # Dropdown bovenaan — DOM-volgorde: selector → banner → resultaten.
        if len(options) > 1:
            with ui.card().classes("w-full").style("background:#f8f8f8"):
                with ui.row().classes("items-center gap-3 w-full no-wrap"):
                    ui.icon("history").classes("text-xl").style(f"color:{ACCENT}")
                    sel = ui.select(
                        options,
                        value=first_dir,
                        label="Run bekijken",
                        on_change=lambda e: self._load(e.value),
                    ).classes("flex-1")
                    sel.tooltip(
                        "Kies een eerdere run om de resultaten ervan te bekijken. "
                        "De actieve projectmap wijzigt niet."
                    )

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
                with ui.row().classes("items-center gap-2 py-1"):
                    ui.icon("history").classes("text-sm").style("color:#888")
                    ui.label("Historische run — niet het actieve project.").classes(
                        "text-sm opacity-60"
                    )

        with self._area:
            files = results_io.find_output_files(output_dir)
            if files:
                if STATE.is_demo and not is_historical:
                    _render_demo_next_steps()
                _ResultsView(files)
            else:
                error_banner(
                    "Geen outputbestanden gevonden voor deze run.",
                    "De run is mogelijk niet succesvol afgerond.",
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
            with ui.column().classes("w-full items-center text-center gap-3 py-12"):
                ui.icon("query_stats").classes("text-6xl opacity-40")
                ui.label("Nog geen resultaten").classes("text-xl font-medium")
                ui.label(
                    "Nog geen voorspelling uitgevoerd. Ga naar Uitvoeren om de "
                    "pipeline te starten. Na afloop verschijnen hier de resultaten "
                    "per opleiding."
                ).classes("text-sm opacity-70 max-w-md")
                ui.button(
                    "Naar Uitvoeren",
                    on_click=lambda: ui.navigate.to("/run"),
                ).props("unelevated")
                ui.button(
                    "Bekijk demo-resultaten",
                    icon="science",
                    on_click=lambda: ui.navigate.to("/"),
                ).props("flat")


def _render_demo_next_steps() -> None:
    """Vervolgstappen na de demo (#355)."""
    # Pas hier importeren: deze pagina's worden naast deze module geregistreerd.
    from gui.pages import home
    from gui.pages import run as run_page

    def _other_week() -> None:
        run_page.prefill(
            dataset="CWF",
            years=[int(home.DEMO_YEAR)],
            weeks=f"{home.DEMO_WEEK} {_LATER_WEEK}",
        )
        ui.navigate.to("/run")

    steps = [
        (
            "date_range",
            "Vergelijk met een latere week",
            f"Week {home.DEMO_WEEK} is vroeg in het jaar. Op Uitvoeren staan week "
            f"{home.DEMO_WEEK} en {_LATER_WEEK} klaar: zie hoe de labels en "
            "intervallen veranderen.",
            "Naar Uitvoeren",
            _other_week,
        ),
        (
            "filter_alt",
            "Pas het filter aan",
            "De demo begint met alleen masters met herkomst Niet-EER. Kies andere "
            "opleidingen bij Configuratie → Geavanceerd → Filteren en draai opnieuw.",
            "Naar Configuratie",
            lambda: ui.navigate.to("/config"),
        ),
        (
            "folder_open",
            "Gebruik je eigen data",
            "Zet een eigen project op met je telbestanden en oktober-bestand.",
            "Project opzetten",
            _confirm_own_project,
        ),
    ]
    with ui.card().classes("w-full"):
        ui.label("De demo is klaar. Wat kun je nu doen?").classes("font-medium")
        with ui.row().classes("w-full gap-4 items-stretch"):
            for icon, title, text, action, handler in steps:
                with ui.column().classes("flex-1 gap-1 min-w-[220px]"):
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        ui.icon(icon).classes("text-xl").style(f"color: {ACCENT}")
                        ui.label(title).classes("text-sm font-medium")
                    ui.label(text).classes("text-sm opacity-70 grow")
                    ui.button(action, on_click=handler).props("outline dense").classes(
                        "px-3"
                    )


def _confirm_own_project() -> None:
    """Vraag bevestiging: een eigen project opzetten sluit de demo."""
    with ui.dialog() as dialog, ui.card():
        ui.label("Demo sluiten en een eigen project opzetten?").classes(
            "text-lg font-medium"
        )
        ui.label(
            "Er kan één project tegelijk open zijn. Wil je de uitkomsten van de demo "
            "bewaren, download ze dan eerst."
        ).classes("text-sm opacity-80 max-w-md")

        def _start() -> None:
            STATE.project_dir = None
            STATE.config_saved = False
            ui.navigate.to("/wizard")

        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Annuleren", on_click=dialog.close).props("flat")
            ui.button("Project opzetten", on_click=_start).props("unelevated")
    dialog.open()


def _curve_figure(
    curve: applicant_curve.ApplicantCurve, year: int, week: int
) -> go.Figure:
    """Lijngrafiek: het prognosejaar in kleur, eerdere jaren in grijstinten."""
    greys = ["#8a8a8a", "#b0b0b0", "#d0d0d0"]
    fig = go.Figure()
    for y in sorted(curve.years):
        points = curve.years[y]
        current = y == year
        color = ACCENT if current else greys[min(year - y, len(greys)) - 1]
        fig.add_scatter(
            x=[p[0] for p in points],
            y=[p[2] for p in points],
            customdata=[p[1] for p in points],
            name=str(y),
            mode="lines+markers" if len(points) == 1 else "lines",
            line=dict(color=color, width=3 if current else 1.5),
            hovertemplate="week %{customdata}: %{y:.0f}<extra>" + str(y) + "</extra>",
        )
    ticks = {p[0]: p[1] for points in curve.years.values() for p in points}
    # Hooguit een stuk of tien weeknummers op de as.
    shown = sorted(ticks)[:: max(1, len(ticks) // 10)]
    fig.add_vline(
        x=curve.week_position,
        line_dash="dot",
        line_color="#333333",
        annotation_text=f"week {week}",
        annotation_position="top",
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=25, b=10),
        height=280,
        separators=",.",
        plot_bgcolor="white",
        showlegend=True,
        legend=dict(orientation="h", y=-0.25),
        xaxis=dict(
            title="Week", tickmode="array", tickvals=shown, ticktext=[ticks[t] for t in shown]
        ),
        yaxis=dict(title="Gewogen aanmeldingen", rangemode="tozero", gridcolor="#eeeeee"),
    )
    return fig


class _ResultsView:
    """Rendert het resultatenoverzicht voor een gekozen outputbestand."""

    def __init__(self, files: list[tuple[str, str]]) -> None:
        self._files = files
        self._path = files[0][1]
        self._config = self._load_project_config()
        self._params = CWFParams.from_config(self._config)
        #: Gekozen tabelfilters; blijven staan bij een ander jaar of andere week.
        self._filters: dict[str, str | None] = {}
        self._build()

    def _load_project_config(self) -> dict:
        """Configuratie van het project bij deze uitvoer (leeg als die ontbreekt)."""
        project = applicant_curve.project_dir_of(os.path.dirname(self._path))
        try:
            return config_io.load_config(
                os.path.join(project, "configuration", "configuration.json")
            )
        except (OSError, ValueError):
            return {}

    def _build(self) -> None:
        # Bestandskeuze (bij meerdere outputs).
        if len(self._files) > 1:
            ui.select(
                {path: label for label, path in self._files},
                value=self._path,
                label="Outputbestand",
                on_change=self._on_file_change,
            ).classes("w-full max-w-md")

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
                df = results_io.load_output(self._path)
            except Exception as exc:  # noqa: BLE001 — elk onleesbaar bestand (ook BadZipFile)
                # Een kapot of half geschreven bestand mag de pagina nooit laten
                # crashen; toon wat er mis is en laat de rest bruikbaar (#322).
                error_banner(
                    "Het resultaatbestand kon niet worden gelezen.",
                    f"Bestand: {self._display_path()}. Details: {exc}",
                )
                return

            self._moments = results_io.prediction_moments(
                df, get_final_academic_week(self._config)
            )
            self._df = df
            if self._moments:
                self._year = max(self._moments)
                self._week = self._moments[self._year][-1]
                self._render_moment_select()
            self._content = ui.column().classes("w-full gap-4")
            self._render_content()
            self._render_dashboards()
            with ui.row().classes("items-center gap-2"):
                self._render_audit_button()
                self._render_download_button()

    # --- Voorspeld jaar en week -----------------------------------------------

    def _render_moment_select(self) -> None:
        """Keuze van jaar en week, als de run er meer dan één heeft (#355)."""
        if len(self._moments) == 1 and len(self._moments[self._year]) == 1:
            return
        with ui.card().classes("w-full"):
            with ui.row().classes("items-center gap-4"):
                ui.select(
                    sorted(self._moments, reverse=True),
                    value=self._year,
                    label="Collegejaar",
                    on_change=self._on_year_change,
                ).classes("w-40")
                self._week_select = ui.select(
                    self._moments[self._year],
                    value=self._week,
                    label="Voorspelweek",
                    on_change=self._on_week_change,
                ).classes("w-40")
                ui.label(
                    "Deze run bevat meerdere jaren of weken. Tegels, tabel en totalen "
                    "gaan over deze keuze."
                ).classes("text-sm opacity-60")

    def _on_year_change(self, e) -> None:
        self._year = e.value
        weeks = self._moments[self._year]
        week = self._week if self._week in weeks else weeks[-1]
        if self._week_select.value == week:
            self._week_select.set_options(weeks)
            self._render_content()
        else:
            # Een andere week zet via _on_week_change ook de inhoud goed.
            self._week_select.set_options(weeks, value=week)

    def _on_week_change(self, e) -> None:
        self._week = e.value
        self._render_content()

    def _render_content(self) -> None:
        """Render alles wat over het gekozen jaar en de gekozen week gaat."""
        df = self._df
        if self._moments:
            df = results_io.select_moment(df, self._year, self._week)
        self._content.clear()
        with self._content:
            self._render_kpis(df)
            self._render_model_comparison(df)
            self._render_programme_table(df)

    def _render_dashboards(self) -> None:
        """Knoppen naar de interactieve dashboards van deze run (#322)."""
        output_dir = os.path.dirname(self._path)
        if STATE.output_dir is None or os.path.realpath(output_dir) != os.path.realpath(
            STATE.output_dir
        ):
            return  # historische run: dashboards horen bij een ander project
        links = results_io.dashboard_links(output_dir, os.path.basename(self._path))
        with ui.card().classes("w-full"):
            ui.label("Interactieve dashboards").classes("font-medium")
            if not links:
                ui.label(
                    "Voor deze run zijn geen dashboards gemaakt (bijvoorbeeld een "
                    "run vanaf de opdrachtregel zonder --dashboard). Draai de "
                    "voorspelling opnieuw via Uitvoeren; de GUI maakt ze altijd."
                ).classes("text-sm opacity-60")
                return
            ui.label(
                "Opent in een nieuw tabblad: per opleiding het verloop, de fout en "
                "de betrouwbaarheid."
            ).classes("text-sm opacity-60")
            with ui.row().classes("gap-2 flex-wrap"):
                for label, rel in links:
                    # ui.link i.p.v. navigate.to(new_tab=True): dat laatste kan
                    # door een pop-upblokker worden tegengehouden.
                    with ui.link(target=f"/project-dashboards/{rel}", new_tab=True).classes(
                        "no-underline"
                    ).style(
                        f"border: 1px solid {ACCENT}; color: {ACCENT}; border-radius: 4px; "
                        "padding: 6px 14px; display: inline-flex; align-items: center; "
                        "gap: 6px; font-weight: 500; font-size: 14px;"
                    ):
                        ui.icon("open_in_new").classes("text-base")
                        ui.label(label)

    def _on_file_change(self, e) -> None:
        # Herlaad het overzicht voor het gekozen bestand, mét behoud van de keuze.
        self._path = e.value
        self._render_body()

    # --- KPI-tiles ------------------------------------------------------------

    def _render_kpis(self, df) -> None:
        kpis = results_io.compute_kpis(df)
        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(self._path))
        totals = results_io.totals(results_io.programme_rows(df))
        with ui.row().classes("w-full gap-4 items-stretch"):
            self._kpi(
                "Totale voorspelling",
                results_io.format_count(totals["voorspelling"]),
                "groups",
                subtitle=f"werkelijk {results_io.format_count(totals['werkelijk'])}"
                if totals["werkelijk"] is not None
                else "studenten",
            )
            self._kpi("Opleidingen", str(kpis["n_programmes"]), "school")
            best = kpis["best_model"]
            mape = kpis["best_mape"]
            self._kpi(
                "Beste model (MAPE)",
                results_io.format_percentage(mape, 1) if mape is not None else "—",
                "emoji_events",
                subtitle=results_io.model_label(best),
            )
            self._kpi(
                "Voorspelling",
                f"{kpis['year']} · wk {kpis['week']}" if kpis["year"] else "—",
                "event",
            )
            self._kpi(
                "Laatst gegenereerd",
                mtime.strftime("%d-%m %H:%M"),
                "schedule",
            )

    def _kpi(self, label, value, icon, subtitle="") -> None:
        with ui.card().classes("grow items-start"):
            with ui.row().classes("items-center gap-2 no-wrap"):
                ui.icon(icon).classes("text-2xl").style(f"color: {INFO}")
                ui.label(label).classes("text-sm opacity-60")
            ui.label(value).classes("text-2xl font-bold")
            if subtitle:
                ui.label(subtitle).classes("text-xs opacity-60")

    # --- Model-vergelijking ---------------------------------------------------

    def _render_model_comparison(self, df) -> None:
        rows = results_io.prediction_rows(df)
        comparison = results_io.model_comparison(rows)
        if len(comparison) < 2:
            return
        with ui.card().classes("w-full"):
            ui.label("Model-vergelijking (gemiddelde MAE, lager = beter)").classes(
                "font-medium"
            )
            names = list(comparison.keys())
            values = [comparison[n] for n in names]
            best_idx = values.index(min(values))
            colors = [POSITIVE if i == best_idx else INFO for i in range(len(names))]
            labels = [results_io.model_label(n) for n in names]
            fig = go.Figure(go.Bar(x=labels, y=values, marker_color=colors))
            fig.update_layout(
                margin=dict(l=10, r=10, t=10, b=10),
                height=280,
                yaxis_title="Gemiddelde MAE",
            )
            ui.plotly(fig).classes("w-full")

    # --- Opleidingentabel -----------------------------------------------------

    def _render_programme_table(self, df) -> None:
        records = results_io.programme_rows(df)
        has_actuals = any(r.get("werkelijk") is not None for r in records)
        with ui.card().classes("w-full"):
            ui.label(
                "Opleidingen — gesorteerd op absolute afwijking (grootste eerst)"
                if has_actuals
                else "Opleidingen"
            ).classes("font-medium")
            ui.label(
                "Klik op een rij voor de toelichting en het aanmeldverloop."
            ).classes("text-sm opacity-60")
            if not has_actuals:
                # Voor een prognosejaar bestaat de werkelijke instroom nog niet;
                # zonder uitleg lijken de lege kolommen een fout (#322).
                with ui.row().classes("items-start gap-2 no-wrap"):
                    ui.icon("info").classes("text-sm flex-none mt-0.5").style(
                        f"color: {INFO}"
                    )
                    ui.label(
                        "De werkelijke instroom voor dit jaar is nog niet bekend. "
                        "Werkelijk, Afwijking en MAPE vullen zich zodra je "
                        "oktober-bestand dit jaar bevat, of als je een afgerond "
                        "jaar terugkijkend voorspelt."
                    ).classes("text-sm opacity-70")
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
                {
                    "name": "werkelijk",
                    "label": "Werkelijk",
                    "field": "werkelijk",
                    "sortable": True,
                },
                {
                    "name": "afwijking",
                    "label": "Afwijking",
                    "field": "afwijking",
                    "sortable": True,
                },
                {"name": "mape", "label": "MAPE", "field": "mape", "sortable": True},
            ]
            has_cwf = any("betrouwbaarheid" in r for r in records)
            self._render_missing_note(df)
            self._render_legend(has_cwf)
            self._render_table_filters(records, has_cwf)
            if has_cwf:
                columns[4:4] = [
                    {"name": "interval", "label": "Interval", "field": "ondergrens"},
                    {
                        "name": "betrouwbaarheid",
                        "label": "Betrouwbaarheid",
                        "field": "betrouwbaarheid",
                        "sortable": True,
                    },
                ]
            table = ui.table(
                columns=columns,
                rows=records,
                row_key="id",
                pagination=15,
            ).classes("w-full")
            # dense: anders vallen Werkelijk, Afwijking en MAPE buiten beeld.
            table.props(
                'dense wrap-cells rows-per-page-label="Rijen per pagina" '
                'no-data-label="Geen opleidingen gevonden. Pas je zoekopdracht of '
                'filters aan."'
            )
            # Kleurgecodeerde MAPE-cel.
            table.add_slot(
                "body-cell-mape",
                r"""
                <q-td :props="props">
                    <q-badge :color="props.row.kleur" :label="props.value === null ? '—' : (props.value*100).toFixed(1).replace('.', ',')+'%'" />
                </q-td>
                """,
            )
            if has_cwf:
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
                        <q-badge v-if="props.value"
                                 :color="{Groen: 'positive', Oranje: 'warning', Rood: 'negative'}[props.value]"
                                 :label="props.value" />
                    </q-td>
                    """,
                )
            table.on("rowClick", self._on_row_click)
            self._table = table
            self._records = records
            self._apply_filters()

    def _render_missing_note(self, df) -> None:
        """Meld combinaties zonder voorspelling; die tellen niet mee in het totaal."""
        n = results_io.count_without_prediction(df)
        if n:
            ui.label(
                f"Voor {n} {'combinatie' if n == 1 else 'combinaties'} van opleiding, "
                "herkomst en examentype is geen voorspelling gemaakt. Die staan niet in "
                "de tabel en tellen niet mee in het totaal."
            ).classes("text-sm opacity-70")

    def _render_legend(self, has_cwf: bool) -> None:
        """Uitleg bij het label, het interval en de MAPE (#355)."""
        with ui.expansion(
            "Hoe lees je deze tabel?", icon="help_outline", value=True
        ).props("dense").classes("w-full"):
            with ui.column().classes("gap-2 py-1"):
                if has_cwf:
                    for label, meaning in results_io.label_legend(self._params):
                        with ui.row().classes("items-start gap-2 no-wrap"):
                            ui.badge(label, color=_LABEL_COLOR[label]).classes(
                                "w-16 flex-none justify-center mt-0.5"
                            )
                            ui.label(meaning).classes("text-sm opacity-80")
                    level = results_io.format_percentage(self._params.confidence_level)
                    self._legend_line(
                        "Interval",
                        "De marge rond de voorspelling. Het model is erop ingesteld dat "
                        f"de werkelijke instroom in {level} van de gevallen hierbinnen "
                        "valt. Hoe breder, hoe onzekerder.",
                    )
                good = results_io.format_percentage(results_io.MAPE_GOOD_MAX)
                medium = results_io.format_percentage(results_io.MAPE_MEDIUM_MAX)
                self._legend_line(
                    "MAPE",
                    "Hoeveel procent de voorspelling naast de werkelijke instroom zat. "
                    f"Groen: minder dan {good}. Oranje: {good} tot {medium}. Rood: "
                    f"{medium} of meer. Bij kleine opleidingen telt één student al "
                    "zwaar mee.",
                )
                if has_cwf:
                    ui.label(
                        "Het label zegt vooraf hoe zeker de voorspelling is. De MAPE "
                        "zegt achteraf hoe goed hij was. De kleuren kunnen dus "
                        "verschillen."
                    ).classes("text-sm opacity-80")

    @staticmethod
    def _legend_line(term: str, meaning: str) -> None:
        with ui.row().classes("items-start gap-2 no-wrap"):
            ui.label(term).classes("w-16 flex-none text-sm font-medium")
            ui.label(meaning).classes("text-sm opacity-80")

    # --- Zoeken en filteren ---------------------------------------------------

    def _render_table_filters(self, records: list[dict], has_cwf: bool) -> None:
        """Zoekveld en filters boven de tabel, met een totaal van de selectie."""
        fields = [("herkomst", "Herkomst"), ("examentype", "Examentype")]
        if has_cwf:
            fields.append(("betrouwbaarheid", "Betrouwbaarheid"))
        else:
            self._filters["betrouwbaarheid"] = None
        with ui.row().classes("w-full items-center gap-3"):
            ui.input(
                "Zoek opleiding",
                value=self._filters.get("search") or "",
                on_change=lambda e: self._set_filter("search", e.value),
            ).props('clearable debounce=250 placeholder="Naam of code"').classes(
                "grow min-w-[200px]"
            )
            for key, label in fields:
                present = {r[key] for r in records if r.get(key)}
                options = (
                    [name for name in _LABEL_COLOR if name in present]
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
                ).classes("w-44")
        self._selection_label = ui.label("").classes("text-sm opacity-70")

    def _set_filter(self, key: str, value: str | None) -> None:
        self._filters[key] = value
        self._apply_filters()

    def _apply_filters(self) -> None:
        rows = results_io.filter_records(self._records, **self._filters)
        self._table.rows = rows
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
        with ui.dialog() as dialog, ui.card().classes("w-[44rem]").style(
            "max-width: 95vw"
        ):
            ui.label(
                f"{row.get('naam') or row['opleiding']} · {row['herkomst']} · {row['examentype']}"
            ).classes("text-lg font-medium")
            if row.get("jaar") is not None and row.get("week") is not None:
                ui.label(
                    f"Collegejaar {row['jaar']}, voorspeld in week {row['week']}"
                ).classes("text-sm opacity-60 -mt-3")
            labels, values, colors = [], [], []
            if row.get("voorspelling") is not None:
                labels.append("Voorspelling")
                values.append(row["voorspelling"])
                colors.append(ACCENT)
            if row.get("werkelijk") is not None:
                labels.append("Werkelijk")
                values.append(row["werkelijk"])
                colors.append(POSITIVE)
            if labels:
                # Eén reeks per balk: alleen de voorspelling krijgt een foutbalk.
                fig = go.Figure()
                for label, value, color in zip(labels, values, colors):
                    error_y = None
                    if label == "Voorspelling" and row.get("ondergrens") is not None:
                        # Predictie-interval van het CWF-model rond de voorspelling.
                        error_y = dict(
                            type="data",
                            symmetric=False,
                            array=[row["bovengrens"] - value],
                            arrayminus=[value - row["ondergrens"]],
                        )
                    fig.add_bar(x=[label], y=[value], marker_color=color, error_y=error_y)
                fig.update_layout(
                    margin=dict(l=10, r=10, t=10, b=10),
                    height=220,
                    barmode="overlay",
                    showlegend=False,
                    plot_bgcolor="white",
                    yaxis=dict(title="Studenten", gridcolor="#eeeeee"),
                )
                ui.plotly(fig).classes("w-full")
            else:
                ui.label("Geen numerieke waarden om te tonen.").classes(
                    "text-sm opacity-60"
                )
            if row.get("betrouwbaarheid"):
                ui.label(
                    f"Interval {row['ondergrens']:.0f}–{row['bovengrens']:.0f} · "
                    f"betrouwbaarheid {row['betrouwbaarheid']}"
                    if row.get("ondergrens") is not None
                    else f"Betrouwbaarheid {row['betrouwbaarheid']}"
                ).classes("text-sm font-medium")
                ui.label(results_io.label_explanation(row, self._params)).classes(
                    "text-sm opacity-80 -mt-2"
                )
            if row.get("mape") is not None:
                ui.label(f"MAPE: {results_io.format_percentage(row['mape'], 1)}").style(
                    f"color: {_BUCKET_COLOR.get(row['kleur'], '#000')}"
                )
            ui.label("Aanmeldverloop").classes("font-medium mt-2")
            curve_slot = ui.column().classes("w-full gap-1")
            with curve_slot:
                ui.spinner(size="md")
            with ui.row().classes("w-full justify-end"):
                ui.button("Sluiten", on_click=dialog.close).props("flat")
        dialog.on("hide", dialog.delete)
        dialog.open()
        await self._fill_curve(curve_slot, row)

    async def _fill_curve(self, slot: ui.column, row: dict) -> None:
        """Laad het aanmeldverloop buiten de event loop en teken het in ``slot``."""
        try:
            curve = await run.io_bound(
                applicant_curve.curve_for_output,
                os.path.dirname(self._path),
                self._config,
                row,
                is_cwf="betrouwbaarheid" in row,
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
                    "Geen aanmeldverloop beschikbaar: het cumulatieve invoerbestand "
                    "van dit project ontbreekt of bevat deze opleiding niet."
                ).classes("text-sm opacity-60")
                return
            ui.plotly(_curve_figure(curve, row["jaar"], row["week"])).classes("w-full")
            ui.label(
                "Gewogen vooraanmeldingen per week, uit de huidige invoerbestanden van "
                "dit project. De stippellijn is de voorspelweek; wat erna komt, kende "
                "het model nog niet."
            ).classes("text-xs opacity-60")

    # --- Downloaden en audittrail-diff ----------------------------------------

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

    def _render_audit_button(self) -> None:
        ui.button(
            "Vergelijk met vorige run",
            icon="compare_arrows",
            on_click=self._show_audit,
        ).props("outline")

    def _show_audit(self) -> None:
        totaal_path = self._totaal_path()
        if totaal_path is None or not os.path.isfile(totaal_path):
            ui.notify("Geen audittrail gevonden.", type="warning")
            return
        try:
            totaal = results_io.load_output(totaal_path)
        except Exception as exc:  # noqa: BLE001
            ui.notify(f"Audittrail niet leesbaar: {exc}", type="negative")
            return
        diff = results_io.audit_diff(totaal)
        with ui.dialog() as dialog, ui.card().classes("w-[36rem] max-w-full"):
            ui.label("Vergelijking met vorige run").classes("text-lg font-medium")
            if not diff.get("available"):
                ui.label(
                    "Er is nog geen tweede run om mee te vergelijken. Draai de "
                    "pipeline nog eens om verschillen te zien."
                ).classes("text-sm opacity-70")
            else:
                ui.label(f"Nieuwe opleidingen: {len(diff['new_programmes'])}").classes(
                    "font-medium"
                )
                for p in diff["new_programmes"][:20]:
                    ui.label(f"• {p}").classes("text-sm")
                ui.separator()
                ui.label(f"Grote verschuivingen (≥10%): {len(diff['shifts'])}").classes(
                    "font-medium"
                )
                for s in diff["shifts"][:20]:
                    ui.label(
                        f"• {s['opleiding']}: {s['oud']} → {s['nieuw']} "
                        f"({s['verschil'] * 100:+.0f}%)"
                    ).classes("text-sm")
            with ui.row().classes("w-full justify-end"):
                ui.button("Sluiten", on_click=dialog.close).props("flat")
        dialog.open()

    def _totaal_path(self) -> str | None:
        """Leid het bijbehorende ``_totaal``-auditbestand af van het outputpad.

        Geeft ``None`` als het bestand niet de verwachte ``output_``-prefix heeft,
        zodat een onverwachte naam geen misvormd pad oplevert.
        """
        name = os.path.basename(self._path)  # output_first-years_cumulatief.xlsx
        prefix = "output_"
        if not name.startswith(prefix):
            return None
        totaal = "_totaal_" + name[len(prefix) :]
        return os.path.join(os.path.dirname(self._path), totaal)
