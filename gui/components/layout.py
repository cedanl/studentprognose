"""Gedeelde paginaschil: header en zijbalknavigatie.

Implementeert het navigatiemodel uit :mod:`gui.nav`:

De zijbalk is tegelijk navigatie en voortgang: de vier stappen staan op volgorde,
met een vinkje op afgeronde stappen. Nog-niet-toegankelijke bestemmingen staan
uitgeschakeld, zodat de gebruiker de volledige flow ziet zonder vast te lopen. Op
een smal scherm klapt de zijbalk in achter de menuknop.

Zie ``gui/DESIGN.md`` voor de stijlgids.
"""

from __future__ import annotations

import os
import urllib.parse
from collections.abc import Iterator
from contextlib import contextmanager

from nicegui import ui

from gui import hosting, nav, theme
from gui.components import style
from gui.state import STATE


def _navigate(route: str) -> None:
    ui.navigate.to(route)


def _requires_project(route: str) -> bool:
    """True als de route pas zin heeft nadat er een project is gekozen."""
    return route not in ("/", "/wizard")


def _step_completed(route: str) -> bool:
    """True als de wizard-stap voor deze route zijn resultaat al heeft opgeleverd.

    "Afgerond" betekent: er is een blijvend artefact van die stap.

    * ``/wizard`` — het project is aangemaakt (configuratie bestaat).
    * ``/config`` — de configuratie is deze sessie opgeslagen, óf er is al een
      voorspelling gedraaid (die veronderstelt een geldige configuratie).
    * ``/run`` / ``/output`` — er staat minstens één outputbestand klaar.
    """
    if route == "/wizard":
        return STATE.is_initialised
    if route == "/config":
        return STATE.is_initialised and (STATE.config_saved or STATE.has_output)
    if route in ("/run", "/output"):
        return STATE.has_output
    return False


def _drawer(active: str) -> ui.left_drawer:
    """Render de zijbalk met project, stappen en de schakelaar voor foutmeldingen."""
    # value=False + show-if-above: Quasar opent de zijbalk zelf op een breed
    # scherm. Zo is er geen JS-roundtrip nodig (die timet soms) en bedekt hij op
    # een telefoon niet de hele pagina.
    with (
        ui.left_drawer(value=False)
        .props("show-if-above breakpoint=1023 width=256")
        .classes("gap-1 p-4")
        .style(
            f"background:#fff; border-right:1px solid {theme.LINE};"
            "display:flex; flex-direction:column; flex-wrap:nowrap;"
        )
    ) as drawer:
        if STATE.is_initialised:
            _project_block()
        for item in nav.all_items():
            _nav_item(item, active)

        # ── Foutmeldingen delen — gepind onderaan de zijbalk ────────────────
        ui.element("div").style("flex: 1;")  # duwt de schakelaar naar beneden
        from gui.components.consent import consent_toggle

        with ui.element("div").classes("w-full pt-2 pb-3"):
            consent_toggle(active)
    return drawer


def _project_block() -> None:
    """Toon welk project actief is, zodat duidelijk is waarin de pipeline draait."""
    name = os.path.basename(STATE.project_dir or "")
    # Gehost (#350): geen serverpaden tonen, alleen de projectnaam.
    path = "" if hosting.is_hosted() else (STATE.project_dir or "")
    with ui.row().classes("w-full items-center gap-3 no-wrap p-3 mb-2").style(
        f"background:{theme.TINT_YELLOW}; border-radius:14px;"
    ) as block:
        ui.icon("science" if STATE.is_demo else "folder_open").classes("text-xl").style(
            f"color:{theme.PRIMARY}"
        )
        with ui.column().classes("gap-0 min-w-0"):
            ui.label("Demoproject" if STATE.is_demo else "Project").classes(
                "text-xs"
            ).style(f"color:{theme.MUTED}")
            ui.label("Voorbeelddata" if STATE.is_demo else name).classes(
                "text-sm font-semibold w-full truncate"
            )
    block.tooltip(path or name)


def _nav_item(item: nav.NavItem, active: str) -> None:
    """Eén bestemming: actief, afgerond (vinkje), nog te doen of uitgeschakeld."""
    built = nav.is_available(item.route)
    enabled = built and (STATE.is_initialised or not _requires_project(item.route))
    is_active = item.route == active
    done = item.step is not None and _step_completed(item.route)
    # Een uitgeschakelde q-btn vangt geen hover-events, dus de tooltip hangt aan
    # een wrapper zodat de uitleg tóch verschijnt.
    with ui.element("div").classes("sp-nav" + (" is-active" if is_active else "")) as wrapper:
        btn = ui.button(
            item.label,
            icon=item.icon,
            on_click=(lambda r=item.route: _navigate(r)) if enabled else None,
        ).props(f"flat align=left color={'primary' if is_active else 'grey-9'}")
        if is_active:
            btn.props("aria-current=page")
        if done:
            btn.props("icon-right=check_circle")
        if not enabled:
            btn.props("disable")
            wrapper.tooltip(
                "Kies eerst een project (stap 1)" if built else "Nog in ontwikkeling"
            )


def _feedback_button() -> None:
    """Ronde ?-knop rechtsonder op elke pagina die het feedbackvenster opent."""
    feedback = _feedback_dialog()
    with ui.page_sticky(position="bottom-right", x_offset=20, y_offset=20):
        (
            ui.button(icon="question_mark", on_click=feedback.open)
            .props("round unelevated color=accent")
            .tooltip("Feedback geven")
        )


#: Ontvanger van feedback uit de GUI.
FEEDBACK_ADDRESS = "ceda@surf.nl"


def feedback_mailto(text: str) -> str:
    """Bouw een ``mailto:``-link met de feedback als berichttekst.

    De GUI heeft geen eigen verzendkanaal; de feedback gaat via het
    mailprogramma van de gebruiker, zodat er niets stil verloren gaat (#322).

    Args:
        text: De door de gebruiker ingevoerde feedback.

    Returns:
        Een URL-gecodeerde ``mailto:``-link.
    """
    query = urllib.parse.urlencode(
        {"subject": "Feedback Studentprognose-GUI", "body": text.strip()},
        quote_via=urllib.parse.quote,
    )
    return f"mailto:{FEEDBACK_ADDRESS}?{query}"


def _feedback_dialog() -> ui.dialog:
    """Bouw het feedback-dialoogvenster en geef de referentie terug."""
    with ui.dialog() as dialog, ui.card().style(
        "width: 440px; max-width: 95vw; border-radius: 16px; overflow: hidden; padding: 0;"
    ):
        with ui.row().classes("w-full items-center justify-between px-5 pt-4 pb-3").style(
            "border-bottom: 1px solid #f0f0f0;"
        ):
            with ui.row().classes("items-center gap-2 no-wrap"):
                ui.icon("chat_bubble_outline").classes("text-xl").style(
                    f"color: {theme.ACCENT}"
                )
                ui.label("Feedback geven").classes("font-semibold text-base")
            ui.button(icon="close", on_click=dialog.close).props(
                "flat round dense color=grey-6"
            )

        with ui.column().classes("w-full gap-4 px-5 pt-4 pb-5"):
            ui.label(
                "Deel jouw gedachten, ideeën of meldingen. Je mailprogramma opent "
                "met je tekst; verstuur de mail daar."
            ).classes("text-sm leading-relaxed").style("color: #666;")
            feedback_text = ui.textarea(placeholder="Typ hier jouw feedback…").props(
                "outlined autogrow"
            ).classes("w-full").style("font-size: 14px;")
            with ui.row().classes("w-full items-center justify-between no-wrap gap-2"):
                with ui.row().classes("items-center gap-1 no-wrap"):
                    ui.icon("mail_outline").classes("text-sm").style("color: #aaa;")
                    ui.label(FEEDBACK_ADDRESS).classes("text-xs font-mono").style(
                        "color: #aaa;"
                    )
                with ui.row().classes("gap-2 no-wrap"):
                    ui.button("Annuleren", on_click=dialog.close).props(
                        "flat color=grey-7"
                    )

                    def _send() -> None:
                        text = feedback_text.value or ""
                        if not text.strip():
                            ui.notify("Typ eerst je feedback.", type="warning", position="top")
                            return
                        dialog.close()
                        ui.navigate.to(feedback_mailto(text))
                        ui.notify(
                            "Je mailprogramma wordt geopend — verstuur de mail daar.",
                            type="info",
                            position="top",
                            timeout=5000,
                        )

                    ui.button("Open in mail", icon="send", on_click=_send).props(
                        "unelevated color=accent"
                    )
    return dialog


def _account_menu() -> None:
    """Gehost (#350): wie is ingelogd, eigen data verwijderen en uitloggen."""
    from gui.auth import current_user, is_anonymous

    username = current_user() or ""
    anonymous = is_anonymous(username)
    tooltip = "Werkruimte in deze browser" if anonymous else username
    with ui.button(icon="account_circle").props("flat dense round color=grey-9").tooltip(
        tooltip
    ):
        with ui.menu():
            with ui.column().classes("px-4 py-2 gap-0").style("max-width:280px"):
                if anonymous:
                    ui.label("Je werkt zonder inloggen").classes("text-sm font-medium")
                    ui.label(
                        "Je werkruimte hoort bij deze browser. Wis je je "
                        "cookies of gebruik je een andere browser, dan begin "
                        "je opnieuw."
                    ).classes("text-xs opacity-60")
                else:
                    ui.label("Ingelogd als").classes("text-xs opacity-60")
                    ui.label(username).classes("text-sm font-medium")
            ui.separator()
            ui.menu_item("Mijn data verwijderen", on_click=_confirm_delete_data)
            if hosting.get_config().auth == "password":
                ui.menu_item(
                    "Uitloggen", on_click=lambda: ui.navigate.to("/logout")
                )


def _confirm_delete_data() -> None:
    """Vraag bevestiging en verwijder daarna alle data van deze gebruiker."""
    from gui.auth import current_user
    from gui.run_queue import get_queue
    from gui.state import REGISTRY

    username = current_user()
    if username is None:
        ui.navigate.reload()
        return

    def _delete() -> None:
        if get_queue().is_busy(username):
            ui.notify(
                "Je hebt nog een run die draait of wacht. Stop die eerst.",
                type="warning",
            )
            return
        hosting.delete_user_data(username)
        REGISTRY.forget(username)
        dialog.close()
        ui.notify("Al je data is verwijderd.", type="positive")
        ui.navigate.to("/")

    with ui.dialog() as dialog, ui.card().classes("w-[30rem] max-w-full"):
        ui.label("Al je data verwijderen?").classes("text-lg font-medium")
        ui.label(
            "Dit verwijdert al je projecten op de server: geüploade bestanden, "
            "configuratie, uitkomsten en dashboards, en je instellingen. Dit kan "
            "niet ongedaan worden gemaakt."
        ).classes("text-sm")
        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Annuleren", on_click=dialog.close).props("flat")
            ui.button("Verwijderen", icon="delete_forever", on_click=_delete).props(
                "unelevated color=negative"
            )
    dialog.open()


def _header(title: str, drawer: ui.left_drawer) -> None:
    """Witte balk met menuknop (smal scherm), woordmerk, paginatitel en acties."""

    def _reset() -> None:
        STATE.project_dir = None
        STATE.config_saved = False
        ui.navigate.to("/")

    with (
        ui.header(elevated=False)
        .classes("items-center justify-between no-wrap px-4 py-2")
        .style(f"background:#fff; color:{theme.INK}; border-bottom:1px solid {theme.LINE};")
    ):
        with ui.row().classes("items-center gap-3 no-wrap"):
            ui.button(icon="menu", on_click=drawer.toggle).props(
                'flat round dense color=grey-9 aria-label="Menu"'
            ).classes("lt-md")
            with ui.link(target="/").classes("no-underline").style(f"color:{theme.INK}"):
                with ui.row().classes("items-center gap-2 no-wrap"):
                    ui.image("/gui-assets/logo.svg").classes("w-9 h-9")
                    ui.html(
                        '<span style="font-size:18px;font-weight:700;letter-spacing:-.4px">'
                        f'Student<span style="color:{theme.HIGHLIGHT}">prognose</span></span>'
                    )
            ui.label(title).classes("text-sm gt-sm pl-3").style(
                f"color:{theme.MUTED}; border-left:1px solid {theme.LINE}"
            )
        with ui.row().classes("items-center gap-3 no-wrap"):
            ui.image("/gui-assets/npuls-logo.svg").classes("w-24 gt-xs").props(
                'alt="Npuls" fit=contain no-spinner'
            )
            if STATE.is_initialised:
                ui.button("Reset", icon="restart_alt", on_click=_reset).props(
                    "flat dense color=grey-9"
                ).classes("sp-reset").tooltip("Sluit dit project en ga terug naar de start")
            if hosting.is_hosted():
                _account_menu()


@contextmanager
def page_shell(active: str, title: str) -> Iterator[None]:
    """Render de header + zijbalk en yield de content.

    Args:
        active: Route van de actieve pagina.
        title: Titel in de header.
    """
    style.apply()
    drawer = _drawer(active)
    _header(title, drawer)
    _feedback_button()

    with ui.column().classes("sp-page w-full max-w-6xl mx-auto px-6 pt-2 pb-24 gap-4"):
        # Keuze over foutmeldingen overnemen in een project zonder keuze (#336).
        from gui.components.consent import sync_active_project

        sync_active_project()
        yield
