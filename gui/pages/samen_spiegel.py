"""Ruilspiegel: deel je prognose en zie hoe je staat tegenover vergelijkbare opleidingen.

Voorbeeldpagina met verzonnen cijfers (zie :mod:`gui.samen_data`). De vergelijking gaat
pas open nadat je je eigen cijfers "deelt": geef om te krijgen.
"""

from __future__ import annotations

from urllib.parse import urlencode

from nicegui import ui

from gui import nav, theme
from gui import samen_data as data
from gui.components import samen
from gui.components.layout import page_shell
from gui.state import STATE

ROUTE = "/samen/spiegel"

_VERDICT = {
    data.IN_LINE: "In lijn",
    data.ABOVE: "Hoger",
    data.BELOW: "Lager",
    data.HIDDEN: "Kleine groep",
}


def create() -> None:
    """Registreer de route ``/samen/spiegel``."""
    nav.register_route(ROUTE)

    @ui.page(ROUTE)
    def mirror_page() -> None:
        ui.add_css(samen.CSS)
        with page_shell(active=ROUTE, title="Ruilspiegel"):
            samen.page_intro(
                "Ruilspiegel",
                "Deel je prognose en zie hoe je staat tegenover vergelijkbare opleidingen.",
            )
            _MirrorView()


class _MirrorView:
    """Wisselt tussen het slot en de open spiegel."""

    def __init__(self) -> None:
        self._body = ui.column().classes("w-full gap-4")
        self._render()

    def _render(self) -> None:
        self._body.clear()
        with self._body:
            if STATE.mirror_shared:
                self._render_mirror()
            else:
                self._render_gate()

    def _set_shared(self, shared: bool) -> None:
        STATE.mirror_shared = shared
        if not shared:
            STATE.exchange = None  # zonder eigen cijfers valt er niets te ruilen
        self._render()

    def _render_gate(self) -> None:
        last = data.FORECAST_YEAR - 1
        samen.gate(
            give=(
                "Vier aantallen per opleiding, geen gegevens over studenten. Anderen zien "
                "alleen het groepscijfer, nooit jouw regels of je naam."
            ),
            columns=[
                "Opleiding",
                "Aangemeld vorig jaar",
                "Aangemeld nu",
                f"Instroom {last}",
                f"Prognose {data.FORECAST_YEAR}",
            ],
            rows=[
                [
                    p.name,
                    *map(
                        data.fmt_int,
                        (p.applicants_last, p.applicants_now, p.intake_last, p.forecast),
                    ),
                ]
                for p in data.programmes()
            ],
            get=[
                "Per opleiding: wijk jij af, of ziet iedereen dit?",
                "Waar het verschil ontstaat: vóór of ná het aanmelden",
                f"Een groepscijfer vanaf {data.MIN_GROUP} andere instellingen",
            ],
            button="Deel en open de spiegel",
            on_share=lambda: self._set_shared(True),
        )

    def _render_mirror(self) -> None:
        programmes = data.ordered_programmes()
        positions = {p.name: data.mirror_position(p) for p in programmes}
        counts = list(positions.values())
        differs = counts.count(data.ABOVE) + counts.count(data.BELOW)
        samen.shared_bar(
            f"Je {len(programmes)} opleidingen tellen nu mee in het groepscijfer dat "
            f"{data.PARTICIPANTS[data.HBO]} andere hogescholen zien.",
            lambda: self._set_shared(False),
        )
        samen.conclusion(
            f"Bij {differs} opleidingen verwacht jij iets anders dan de groep",
            [
                ("lager", str(counts.count(data.BELOW))),
                ("hoger", str(counts.count(data.ABOVE))),
                ("in lijn", str(counts.count(data.IN_LINE))),
            ],
        )
        with ui.element("div").classes("sp-cmp-two"):
            with ui.card().classes("w-full gap-3"):
                ui.label(
                    f"Verwachte instroom {data.FORECAST_YEAR} vergeleken met "
                    f"{data.FORECAST_YEAR - 1}"
                ).classes("text-lg font-semibold px-3")
                samen.legend("Midden van de groep", band=True)
                rows = []
                for p in programmes:
                    band = data.group_band(p.peers_forecast)
                    rows.append(
                        samen.CompareRow(
                            p.name,
                            positions[p.name],
                            _VERDICT[positions[p.name]],
                            p.growth,
                            *((band.mid, band.low, band.high) if band else (None,)),
                        )
                    )
                listing = samen.CompareList(rows, self._show_detail)
            self._detail = ui.card().classes("w-full gap-4").props("aria-live=polite")
        self._by_name = {p.name: p for p in programmes}
        listing.select(programmes[0].name)
        self._render_table(programmes)
        samen.next_page(
            "Wil je weten of een daling in de hele sector speelt?",
            "Naar landelijk beeld",
            "/samen/landelijk",
        )

    def _show_detail(self, name: str) -> None:
        programme = self._by_name[name]
        applicants = data.group_band(programme.peers_applicants)
        forecast = data.group_band(programme.peers_forecast)
        self._detail.clear()
        with self._detail:
            ui.label(programme.name).classes("text-lg font-semibold")
            with ui.element("div").classes("w-full").style(
                "display:grid; grid-template-columns:minmax(0,1fr) auto auto; gap:6px 20px;"
                "align-items:baseline"
            ):
                for head in ("", "Jij", "Groep"):
                    ui.label(head).classes("text-xs text-right").style(f"color:{theme.MUTED}")
                for label, mine, band in (
                    ("Aanmeldingen", programme.applicant_growth, applicants),
                    ("Verwachte instroom", programme.growth, forecast),
                ):
                    ui.label(label).classes("text-sm")
                    ui.label(data.fmt_pct(mine)).classes("sp-num text-2xl font-bold text-right")
                    ui.label(data.fmt_pct(band.mid) if band else "–").classes(
                        "sp-num text-2xl text-right"
                    ).style(f"color:{theme.MUTED}")
            ui.label(data.mirror_reading(programme)).classes("text-sm").style("line-height:1.6")
            samen.question(data.mirror_question(programme))
            running = STATE.exchange
            if running is not None and running.is_running:
                label, target = "Naar je lopende verzoek", running.programme
            else:
                label, target = "Vergelijk met een hogeschool", programme.name
            ui.button(
                label,
                icon="groups",
                on_click=lambda: ui.navigate.to(
                    f"/samen/verzoek?{urlencode({'opleiding': target})}"
                ),
            ).props("unelevated").classes("w-full")

    @staticmethod
    def _render_table(programmes: list[data.Programme]) -> None:
        rows = []
        for p in programmes:
            applicants = data.group_band(p.peers_applicants)
            band = data.group_band(p.peers_forecast)
            rows.append(
                [
                    p.name,
                    data.fmt_pct(p.applicant_growth),
                    data.fmt_pct(applicants.mid) if applicants else "–",
                    data.fmt_pct(p.growth),
                    data.fmt_pct(band.mid) if band else "–",
                    f"{data.fmt_pct(band.low)} tot {data.fmt_pct(band.high)}" if band else "–",
                    str(p.n_peers),
                ]
            )
        with ui.expansion("Bekijk als tabel", icon="table_chart").classes("w-full"):
            samen.data_table(
                [
                    "Opleiding",
                    "Aanmeldingen jij",
                    "Aanmeldingen groep",
                    "Instroom jij",
                    "Instroom groep",
                    "Middelste helft",
                    "Andere instellingen",
                ],
                rows,
            )
