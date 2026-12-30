"""Feedback: het externe formulier in de pagina, met een nieuw tabblad als reserve (#360)."""

from __future__ import annotations

import html
import urllib.parse

from nicegui import ui

from gui import feedback, hosting, nav, theme
from gui.components.layout import page_shell
from gui.components.states import section_title


def _iframe_html(url: str) -> str:
    """Het ingesloten formulier; het formulier krijgt het adres van de GUI niet mee."""
    return (
        f'<iframe src="{html.escape(feedback.embed_url(url))}" title="Feedbackformulier" '
        'referrerpolicy="no-referrer" style="display:block; width:100%; '
        f'height:max(480px, calc(100vh - 290px)); border:1px solid {theme.LINE}; '
        'border-radius:18px; background:#fff"></iframe>'
    )


def _render(url: str) -> None:
    host = urllib.parse.urlsplit(url).hostname
    with page_shell(nav.FEEDBACK.route, "Feedback"):
        with ui.row().classes("w-full items-end justify-between gap-3"):
            section_title("Wat vind je ervan?", "Met je antwoorden maken we de tool beter.")
            # Een echte link: een browser blokkeert die niet als pop-up.
            button = ui.button("Openen in nieuw tabblad", icon="open_in_new").props(
                'outline type=a target=_blank rel="noopener noreferrer"'
            )
            button.props["href"] = url
        ui.html(_iframe_html(url), sanitize=False).classes("w-full")
        ui.label(
            f"Zie je geen formulier? Open het dan in een nieuw tabblad. Het formulier staat op "
            f"{host}; deze tool bewaart je antwoorden niet. Vul geen namen of "
            "studentgegevens in."
        ).classes("text-sm").style(f"color:{theme.MUTED}")


def create() -> None:
    """Registreer de pagina, tenzij de beheerder feedback heeft uitgezet."""
    url = hosting.get_config().feedback_url
    if url is None:
        return
    nav.register_route(nav.FEEDBACK.route)

    @ui.page(nav.FEEDBACK.route)
    def _page() -> None:
        _render(url)
