"""Methodologie-pagina: het interactieve sporen-schema.

Bereikbaar via de "Methodologie"-knop op de startpagina. Toont de flow van de
voorspelsporen; klik op een spoor opent de
uitgebreide methodologie-documentatie.
"""

from __future__ import annotations

from nicegui import ui

from gui import nav, theme, viz
from gui.components.layout import page_shell
from gui.components.states import section_title

_TRACK_DETAILS: list[tuple[str, str, str | None, str, str]] = [
    (
        "verified",
        "CWF",
        "aanbevolen",
        "Voorspelt de eindinstroom rechtstreeks uit de aanmeldingen, met een "
        "predictie-interval en een betrouwbaarheidslabel per prognose.",
        "Het confidence-weighted forecast-model vermenigvuldigt de huidige "
        "aanmeldingen met een recency-gewogen ratio uit eerdere jaren en weegt dat "
        "af tegen de instroom van vorig jaar, afhankelijk van hoe ver de "
        "aanmeldcyclus is. Opleidingen met weinig historie lenen van vergelijkbare "
        "opleidingen. Het label (Groen/Oranje/Rood) vertelt hoe goed het model het "
        "op dit moment van het jaar in het verleden deed. Gebaseerd op het model "
        "van Radboud Institutional Research.",
    ),
    (
        "show_chart",
        "Cumulatief",
        None,
        "Analyseert de wekelijkse aanmeldcurve en extrapoleert naar de verwachte "
        "eindinstroom.",
        "SARIMA modelleert het meerjarige seizoenspatroon in de aanmeldingen; "
        "XGBoost verfijnt de prognose daarna op basis van opleiding-specifieke "
        "kenmerken. Robuust voor opleidingen met ≥ 3 jaar aanmeldhistorie en een "
        "stabiel aanmeldpatroon. Let op bij nieuwe programma's of jaren met een "
        "structuurbreuk — het model heeft dan te weinig historische basis.",
    ),
    (
        "person_search",
        "Individueel",
        None,
        "Schat per aanmelding de kans dat iemand zich daadwerkelijk inschrijft, "
        "en telt die kansen op tot een totaalprognose.",
        "Een XGBoost-classifier weegt kenmerken als herkomst, aanmeldmoment, "
        "opleidingstype en aanmeldhistorie. Naast het totaal geeft dit spoor "
        "inzicht in de verwachte samenstelling van de instroom — handig voor "
        "numerus-fixus-berekeningen en wervingsanalyse. Minder betrouwbaar vroeg "
        "in het seizoen, wanneer het aantal aanmeldingen nog klein is.",
    ),
    (
        "merge_type",
        "Beide",
        None,
        "Combineert cumulatief en individueel in één ensemble-prognose.",
        "Twee onafhankelijke modellen compenseren elkaars zwakten: het cumulatieve "
        "spoor is robuust bij weinig aanmeldingen en stabiele patronen; het "
        "individuele spoor reageert sneller op plotselinge verschuivingen in de "
        "samenstelling. Het gewogen gemiddelde is aanpasbaar via de configuratie.",
    ),
]


def create() -> None:
    """Registreer de route ``/methodologie``."""
    nav.register_route("/methodologie")

    @ui.page("/methodologie")
    def methodology_page() -> None:
        with page_shell(active="/methodologie", title="Methodologie"):
            section_title(
                "Zo komt de prognose tot stand",
                "Klik op een onderdeel voor de uitgebreide documentatie.",
            )
            with ui.card().classes("w-full"):
                # Op een telefoon schuift het schema opzij in plaats van dat de
                # tekst onleesbaar klein wordt.
                with ui.element("div").classes("w-full overflow-x-auto"):
                    ui.html(viz.flow_svg()).style("min-width:760px")

            section_title("De modellen in woorden")
            with ui.card().classes("w-full gap-0").style("padding:8px 24px"):
                for i, (icon, name, badge, lead, body) in enumerate(_TRACK_DETAILS):
                    with (
                        ui.expansion(value=i == 0)
                        .classes("w-full")
                        .props('header-class="px-0" expand-icon-class="text-black"')
                        .style(f"border-top:1px solid {theme.LINE}" if i else "") as row
                    ):
                        with row.add_slot("header"):
                            with ui.row().classes("items-center gap-3 grow no-wrap py-2"):
                                ui.icon(icon).classes("text-2xl").style(
                                    f"color:{theme.PRIMARY if badge else theme.MUTED}"
                                )
                                ui.label(name).classes("font-semibold")
                                if badge:
                                    ui.badge(badge)
                        with ui.column().classes("gap-2 pb-4 pl-9").style(
                            "max-width:75ch; line-height:1.6"
                        ):
                            ui.label(lead).classes("font-medium")
                            ui.label(body).classes("text-sm")

            with ui.row().classes("gap-2 flex-wrap"):
                ui.button(
                    "Ga naar documentatie",
                    icon="open_in_new",
                    on_click=lambda: ui.navigate.to(
                        "https://cedanl.github.io/studentprognose"
                    ),
                ).props("outline")
                ui.button(
                    "Naar Uitvoeren",
                    icon="play_arrow",
                    on_click=lambda: ui.navigate.to("/run"),
                ).props("unelevated")
