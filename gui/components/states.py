"""Herbruikbare UX-state-componenten.

Elke pagina gebruikt deze bouwstenen, zodat een lege pagina, een fout en een
melding er overal hetzelfde uitzien. Zie ``gui/DESIGN.md`` voor de
achterliggende stijlgids.
"""

from __future__ import annotations

from collections.abc import Callable

from nicegui import ui

from gui import theme


def empty_state(
    *,
    icon: str,
    title: str,
    message: str,
    action_label: str | None = None,
    on_action: Callable[[], None] | None = None,
) -> None:
    """Render een leegsituatie met icoon, uitleg en optionele call-to-action.

    Gebruikt door pagina's die nog geen data/project hebben, zodat de gebruiker
    altijd een volgende stap ziet in plaats van een leeg scherm.
    """
    with ui.column().classes("w-full items-center text-center gap-3 py-12"):
        with ui.element("div").classes("sp-tile").style(
            f"width:72px; height:72px; border-radius:22px; font-size:34px;"
            f"background:{theme.NPULS_YELLOW}; color:{theme.PRIMARY}"
        ):
            ui.icon(icon)
        ui.label(title).classes("text-xl font-semibold").props("role=heading aria-level=2")
        ui.label(message).classes("text-sm max-w-md").style(f"color:{theme.MUTED}")
        if action_label and on_action is not None:
            ui.button(action_label, on_click=on_action).props("unelevated")


def error_banner(message: str, hint: str | None = None) -> None:
    """Render een foutbanner met een actiegerichte hersteltekst.

    Args:
        message: Wat er misging, in gewone taal.
        hint: Concrete herstelstap (bijv. "Open Configuratie om het pad aan te
            passen"). Optioneel maar sterk aangeraden.
    """
    with (
        ui.card()
        .classes("w-full")
        .props("role=alert")
        .style(f"border:0; background: {theme.TINT_ORANGE}")
    ):
        with ui.row().classes("items-start gap-2 no-wrap"):
            ui.icon("error").style(f"color: {theme.NEGATIVE}").classes("text-xl mt-1")
            with ui.column().classes("gap-1"):
                ui.label(message).classes("font-medium")
                if hint:
                    ui.label(hint).classes("text-sm")


def warning_banner(message: str, details: list[str] | None = None) -> None:
    """Render een waarschuwingsbanner, optioneel met een lijst meldingen.

    Args:
        message: Kernboodschap in gewone taal.
        details: Losse meldingen die onder de boodschap worden opgesomd.
    """
    with (
        ui.card()
        .classes("w-full")
        .style(f"border:0; background: {theme.TINT_YELLOW}"),
        ui.row().classes("items-start gap-2 no-wrap"),
    ):
        ui.icon("warning").style(f"color: {theme.INK}").classes("text-xl mt-1")
        with ui.column().classes("gap-1"):
            ui.label(message).classes("font-medium")
            for detail in details or []:
                ui.label(f"• {detail}").classes("text-sm")


def info_banner(message: str) -> None:
    """Render een neutrale informatiebanner."""
    with (
        ui.card()
        .classes("w-full")
        .style(f"border:0; background: {theme.TINT_BLUE}")
    ):
        with ui.row().classes("items-center gap-2 no-wrap"):
            ui.icon("info").style(f"color: {theme.INFO}").classes("text-xl")
            ui.label(message).classes("text-sm")


def section_title(text: str, subtitle: str | None = None, *, level: int = 1) -> None:
    """Render een kop met toelichting.

    Args:
        text: De kop.
        subtitle: Eén zin eronder.
        level: Kopniveau voor schermlezers; 1 voor de paginatitel.
    """
    with ui.column().classes("gap-1 mt-2"):
        ui.label(text).classes("text-2xl font-bold").style("letter-spacing:-.02em").props(
            f"role=heading aria-level={level}"
        )
        if subtitle:
            ui.label(subtitle).classes("text-sm").style(f"color:{theme.MUTED}")
