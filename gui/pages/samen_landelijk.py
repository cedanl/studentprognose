"""Landelijk beeld: speelt een daling overal, of alleen bij jou?

Voorbeeldpagina met verzonnen cijfers (zie :mod:`gui.samen_data`). Je "deelt" je totalen
per sector en krijgt daarvoor het beeld van alle deelnemers terug.
"""

from __future__ import annotations

from nicegui import ui

from gui import nav, theme
from gui import samen_data as data
from gui.components import charts, samen
from gui.components.layout import page_shell
from gui.state import STATE

ROUTE = "/samen/landelijk"

_VERDICT = {data.IN_LINE: "In lijn", data.ABOVE: "Hoger", data.BELOW: "Lager"}
_SCOPES = {"all": "Alle", data.HBO: "Hogescholen", data.WO: "Universiteiten"}
#: Naam van de groep in grafieken en cijfers, per keuze.
_GROUP = {**_SCOPES, "all": "Alle deelnemers"}


def create() -> None:
    """Registreer de route ``/samen/landelijk``."""
    nav.register_route(ROUTE)

    @ui.page(ROUTE)
    def national_page() -> None:
        ui.add_css(samen.CSS)
        with page_shell(active=ROUTE, title="Landelijk beeld"):
            samen.page_intro(
                "Landelijk beeld",
                "Deel je totalen per sector en zie of een daling overal speelt of alleen bij jou.",
            )
            _NationalView()


class _NationalView:
    """Wisselt tussen het slot en het open landelijke beeld."""

    def __init__(self) -> None:
        self._scope = "all"
        # Begin bij het grootste verschil: daar begint ook het gesprek.
        self._selected = max(
            data.sector_views(), key=lambda v: abs((v.own_growth or 0) - v.growth)
        ).name
        self._body = ui.column().classes("w-full gap-4")
        self._render()

    def _render(self) -> None:
        self._body.clear()
        with self._body:
            if STATE.national_shared:
                self._render_open()
            else:
                self._render_gate()

    def _set_shared(self, shared: bool) -> None:
        STATE.national_shared = shared
        self._render()

    def _render_gate(self) -> None:
        samen.gate(
            give=(
                "Alleen je instroom per sector, geen opleidingen en geen gegevens over "
                "studenten. Anderen zien alleen het totaal van alle deelnemers."
            ),
            columns=[
                "Sector",
                *map(str, data.HISTORY_YEARS),
                f"Prognose {data.FORECAST_YEAR}",
            ],
            rows=[
                [sector, *map(data.fmt_int, data.own_sector_series(sector))]
                for sector in data.SECTORS
            ],
            get=[
                "Per sector: speelt dit overal, of alleen bij jou?",
                f"Het verloop sinds {data.HISTORY_YEARS[0]}, naast dat van jezelf",
                "Een zin die je zo aan je bestuur voorlegt",
            ],
            button="Deel en open het beeld",
            on_share=lambda: self._set_shared(True),
        )

    def _render_open(self) -> None:
        samen.shared_bar(
            f"Je deelt {len(data.SECTORS)} sectortotalen. Samen met jou doen "
            f"{data.participant_count()} instellingen mee.",
            lambda: self._set_shared(False),
        )
        self._buttons: dict[str, ui.button] = {}
        with ui.row().classes("gap-2").props('role=group aria-label="Welke instellingen"'):
            for scope, label in _SCOPES.items():
                self._buttons[scope] = (
                    ui.button(label, color=None, on_click=lambda s=scope: self._set_scope(s))
                    .props("flat dense")
                    .classes("sp-seg")
                )
        self._content = ui.column().classes("w-full gap-4")
        self._set_scope(self._scope)

    def _set_scope(self, scope: str) -> None:
        self._scope = scope
        for key, button in self._buttons.items():
            button.classes(add="is-on" if key == scope else "", remove="" if key == scope else "is-on")
            button.props(f'aria-pressed="{"true" if key == scope else "false"}"')
        self._content.clear()
        with self._content:
            self._render_content()

    def _render_content(self) -> None:
        views = data.sector_views(self._scope)
        total = data.overall(self._scope)
        self._by_name = {v.name: v for v in views}
        figures = [(_GROUP[self._scope].lower(), data.fmt_pct(total.growth))]
        if total.own_growth is not None:
            figures.insert(0, ("jij", data.fmt_pct(total.own_growth)))
        samen.conclusion(data.national_headline(total), figures)
        with ui.element("div").classes("sp-cmp-two"):
            with ui.card().classes("w-full gap-3"):
                ui.label(
                    f"Verwachte instroom {data.FORECAST_YEAR} vergeleken met "
                    f"{data.FORECAST_YEAR - 1}"
                ).classes("text-lg font-semibold px-3")
                samen.legend(_GROUP[self._scope], own=total.own is not None)
                listing = samen.CompareList([self._row(v) for v in views], self._show_detail)
                if total.own is None:
                    ui.label(
                        "Jij bent in dit voorbeeld een hogeschool en staat daarom niet in "
                        "dit beeld."
                    ).classes("text-sm px-3").style(f"color:{theme.MUTED}")
            self._render_detail()
        listing.select(self._selected)
        self._render_table([*views, total])
        samen.next_page(
            "Wil je zien welke opleidingen het verschil maken?",
            "Naar ruilspiegel",
            "/samen/spiegel",
        )

    @staticmethod
    def _row(view: data.SectorView) -> samen.CompareRow:
        if view.own is None:
            direction = data.ABOVE if view.growth > 0 else data.BELOW
            return samen.CompareRow(
                view.name, direction, data.fmt_pct(view.growth), None, view.growth
            )
        position = data.national_position(view)
        return samen.CompareRow(
            view.name, position, _VERDICT[position], view.own_growth, view.growth
        )

    def _render_detail(self) -> None:
        """Kaart die blijft staan, zodat de lijnen meebewegen met de gekozen sector."""
        with ui.card().classes("w-full gap-4").props("aria-live=polite"):
            with ui.column().classes("gap-0"):
                self._title = ui.label("").classes("text-lg font-semibold")
                ui.label(
                    f"Instroom, {data.HISTORY_YEARS[0]} = 100. Stippellijn: prognose."
                ).classes("text-sm").style(f"color:{theme.MUTED}")
            self._chart = ui.echart(self._options(self._selected)).classes("w-full").style(
                "height:210px"
            )
            with ui.column().classes("w-full gap-1"):
                with ui.row().classes("w-full items-center justify-between no-wrap"):
                    ui.label("Zin voor je bestuur").classes("text-sm font-semibold")
                    ui.button("Kopieer", icon="content_copy", on_click=self._copy).props(
                        "flat dense size=12px"
                    )
                self._sentence = ui.label("").classes("text-sm").style("line-height:1.6")
            self._question = samen.question()

    def _options(self, name: str) -> dict:
        view = self._by_name[name]
        return charts.sector_trend(
            [*data.HISTORY_YEARS, data.FORECAST_YEAR],
            data.index_series(view.total),
            data.index_series(view.own) if view.own else None,
            _GROUP[self._scope],
        )

    def _show_detail(self, name: str) -> None:
        self._selected = name
        view = self._by_name[name]
        self._title.set_text(name)
        self._sentence.set_text(data.board_sentence(view, self._scope))
        self._question.set_text(data.national_question(view))
        self._chart.options.clear()
        self._chart.options.update(self._options(name))
        self._chart.update()

    def _copy(self) -> None:
        ui.clipboard.write(self._sentence.text)
        ui.notify("Zin gekopieerd.", type="positive")

    @staticmethod
    def _render_table(views: list[data.SectorView]) -> None:
        last, forecast = data.FORECAST_YEAR - 1, data.FORECAST_YEAR
        columns = ["Sector", f"Deelnemers {last}", f"Prognose {forecast}", "Verschil"]
        if views[0].own is not None:
            columns += [f"Jij {last}", f"Jouw prognose {forecast}", "Jouw verschil"]
        rows = []
        for v in views:
            row = [v.name]
            for series, growth in ((v.total, v.growth), (v.own, v.own_growth)):
                if series is not None and growth is not None:
                    row += [
                        data.fmt_int(series[-2]), data.fmt_int(series[-1]), data.fmt_pct(growth)
                    ]
            rows.append(row)
        with ui.expansion("Bekijk als tabel", icon="table_chart").classes("w-full"):
            samen.data_table(columns, rows)
