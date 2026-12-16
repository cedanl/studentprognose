"""Gedeelde paginaschil: header, zijbalknavigatie en wizard-stepper.

Implementeert het navigatiemodel uit :mod:`gui.nav`:

* **Zijbalk** — vrije navigatie voor terugkerende gebruikers. Nog-niet-gebouwde
  of (bij een ontbrekend project) nog-niet-toegankelijke bestemmingen staan
  uitgeschakeld, zodat de gebruiker de volledige flow ziet zonder in een 404 te
  lopen.
* **Stepper** — lineaire voortgang voor nieuwe gebruikers, met een vinkje op
  afgeronde stappen.

Zie ``gui/DESIGN.md`` voor de stijlgids.
"""

from __future__ import annotations

import os
import urllib.parse
from collections.abc import Iterator
from contextlib import contextmanager

from nicegui import ui

from gui import hosting, nav, theme
from gui.state import STATE
from gui.theme import QUASAR_COLORS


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


def _drawer(active: str) -> None:
    """Render de zijbalk met projectcontext, navigatie-items en de schakelaar voor foutmeldingen."""

    # value=True (i.p.v. None): voorkomt een JS-roundtrip om de vensterbreedte
    # te bepalen bij elke paginaload, die soms binnen 1s timet.
    with ui.left_drawer(value=True, fixed=False).classes("bg-grey-1 gap-1").style(
        "display: flex; flex-direction: column;"
    ):
        # Project-contextblok — toont welk project actief is zodat de gebruiker
        # altijd weet in welke werkmap de pipeline draait.
        if STATE.is_initialised:
            project_name = os.path.basename(STATE.project_dir or "")
            # Gehost (#350): geen serverpaden tonen, alleen de projectnaam.
            path = "" if hosting.is_hosted() else (STATE.project_dir or "")
            short_path = ("…" + path[-28:]) if len(path) > 30 else path
            with ui.element("div").classes("mx-3 mt-3 mb-1 px-3 py-2 rounded-lg").style(
                f"background:{theme.ACCENT}12; border-left:3px solid {theme.ACCENT}"
            ):
                with ui.row().classes("items-center gap-2 no-wrap"):
                    ui.icon("folder_open").classes("text-base").style(
                        f"color:{theme.ACCENT}"
                    )
                    with ui.column().classes("gap-0"):
                        ui.label(project_name).classes(
                            "text-sm font-semibold"
                        ).style("max-width:160px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap")
                        ui.label(short_path).classes("text-xs font-mono opacity-50").style(
                            "max-width:160px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap"
                        )
            ui.separator().classes("mx-3 my-1")
        ui.label("Navigatie").classes("text-xs uppercase opacity-50 px-3 pt-2")
        prev_was_enabled = True
        for item in nav.all_items():
            built = nav.is_available(item.route)
            locked = _requires_project(item.route) and not STATE.is_initialised
            enabled = built and not locked

            # Een wizard-stap (item.step) is óf afgerond óf nog te doen. Afgeronde
            # stappen tonen we zwart met een vinkje; nog-te-doen stappen grijs maar
            # klikbaar, zodat de gebruiker in één oogopslag ziet wat er nog rest.
            is_step = item.step is not None
            is_home = item.route == nav.HOME.route
            completed = _step_completed(item.route)
            todo = enabled and is_step and not completed and item.route != active
            # Losse tools (bijv. Benchmark & tune) horen niet bij de lineaire
            # voortgang; ook die tonen we grijs. Alleen afgeronde stappen en Start
            # blijven zwart.
            is_tool = enabled and not is_step and not is_home
            greyed = (todo or is_tool) and item.route != active

            # Visuele scheiding tussen beschikbare en uitgeschakelde items.
            if not enabled and prev_was_enabled:
                ui.separator().classes("mx-3 my-1 opacity-30")
            prev_was_enabled = enabled

            # Kleur draagt de betekenis: accent (oranje) = actief, zwart = afgerond
            # of altijd-beschikbaar (Start), middengrijs = nog te doen / los
            # hulpmiddel (klikbaar), lichtgrijs = uitgeschakeld.
            if item.route == active:
                color = "accent"
            elif not enabled:
                color = "grey-5"
            elif greyed:
                color = "grey-6"
            else:
                color = "grey-9"

            classes = "w-full justify-start"
            if item.route == active:
                # Zachte oranje tint + linker accentrand voor de actieve pagina.
                classes += " font-medium rounded"

            reason = (
                "Nog in ontwikkeling"
                if not built
                else "Kies eerst een project (stap 1)"
            )

            # Een uitgeschakelde q-btn vangt geen hover-events, dus de tooltip
            # hangt aan een wrapper zodat de uitleg tóch verschijnt.
            with ui.element("div").classes("w-full") as wrapper:
                btn = (
                    ui.button(
                        item.label,
                        icon=item.icon,
                        on_click=(lambda r=item.route: _navigate(r))
                        if enabled
                        else None,
                    )
                    .props(f"flat align=left color={color}")
                    .classes(classes)
                )
                # Vinkje rechts op een afgeronde stap (niet op de actieve pagina).
                if is_step and completed and item.route != active:
                    btn.props("icon-right=check")
                if item.route == active:
                    btn.style(
                        f"background: {theme.ACCENT}1a; "
                        f"border-left: 3px solid {theme.ACCENT}"
                    )
                if todo:
                    wrapper.tooltip("Nog te doen — klik om deze stap uit te voeren")
                if not enabled:
                    btn.props("disable")
                    btn.style("font-size: 12px; opacity: 0.55;")
                    wrapper.tooltip(reason)

        # ── Foutmeldingen delen — gepind onderaan de zijbalk ────────────────
        ui.element("div").style("flex: 1;")  # duwt de schakelaar naar beneden
        ui.separator().classes("mx-3 opacity-50")
        from gui.components.consent import consent_toggle

        with ui.element("div").classes("w-full pt-2 pb-3"):
            consent_toggle(active)


def _feedback_button() -> None:
    """Ronde ?-knop rechtsonder op elke pagina die het feedbackvenster opent."""
    feedback = _feedback_dialog()
    with ui.page_sticky(position="bottom-right", x_offset=20, y_offset=20):
        (
            ui.button(icon="question_mark", on_click=feedback.open)
            .props("round unelevated color=accent")
            .tooltip("Feedback geven")
        )


def _stepper(active: str) -> None:
    """Render een horizontale stap-indicator voor de wizard-flow."""
    active_step = next((i.step for i in nav.WIZARD_FLOW if i.route == active), None)
    if active_step is None:
        return

    with ui.row().classes("w-full items-center gap-1 mb-2"):
        for item in nav.WIZARD_FLOW:
            done = item.step < active_step
            current = item.step == active_step
            if done:
                color, icon = "positive", "check_circle"
            elif current:
                color, icon = "accent", "radio_button_checked"
            else:
                color, icon = "grey-5", "radio_button_unchecked"
            with ui.row().classes("items-center gap-1 no-wrap"):
                ui.icon(icon).props(f"color={color}")
                ui.label(item.label).classes(
                    "text-sm " + ("font-medium" if current else "opacity-60")
                )
            if item.step < len(nav.WIZARD_FLOW):
                ui.separator().props("vertical").classes("mx-1")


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
    with ui.button(icon="account_circle").props("flat dense round color=white").tooltip(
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


@contextmanager
def page_shell(active: str, title: str, *, show_stepper: bool = True) -> Iterator[None]:
    """Render de header + zijbalk (+ optioneel stepper) en yield de content.

    Args:
        active: Route van de actieve pagina.
        title: Titel in de header.
        show_stepper: Toon de wizard-stepper (alleen zinvol op flow-pagina's).
    """
    ui.colors(**QUASAR_COLORS)

    # Zwart app-bar (CEDA/Npuls) met een oranje accentlijn onderaan.
    with (
        ui.header()
        .classes("items-center justify-between q-px-md")
        .style(
            f"background: {theme.PRIMARY}; border-bottom: 3px solid {theme.ACCENT};"
            "position: relative;"
        )
    ):
        with ui.row().classes("items-center gap-2 no-wrap"):
            ui.image("/gui-assets/npuls-logo-white.svg").classes("w-8 h-8")
        # Gecentreerde paginatitel — absoluut gepositioneerd zodat links/rechts vrij zijn.
        ui.label("CEDA").classes("text-lg font-medium text-white").style(
            "position: absolute; left: 50%; transform: translateX(-50%); white-space: nowrap;"
        )
        with ui.row().classes("items-center gap-3 no-wrap"):
            ui.label(title).classes("text-sm text-white opacity-70")
            def _reset() -> None:
                STATE.project_dir = None
                STATE.config_saved = False
                ui.navigate.to("/")
            ui.button("Reset", icon="restart_alt", on_click=_reset).props(
                "flat dense color=white"
            ).tooltip("Reset — terug naar start")
            if hosting.is_hosted():
                _account_menu()

    _drawer(active)
    _feedback_button()

    with ui.column().classes("w-full max-w-5xl mx-auto p-6 gap-4"):
        prev = nav.previous_route(active)
        if prev:
            with ui.row().classes("items-center -ml-2 -mt-2"):
                ui.button(
                    "Terug",
                    icon="arrow_back",
                    on_click=lambda r=prev: ui.navigate.to(r),
                ).props("flat dense color=grey-7").classes("text-sm")
        if show_stepper:
            _stepper(active)
        # Keuze over foutmeldingen overnemen in een project zonder keuze (#336).
        from gui.components.consent import sync_active_project

        sync_active_project()
        yield
        # "Volgende"-knop onderaan — alleen voor wizard-flow pagina's die hun
        # eigen navigatie niet regelen (/wizard heeft stepper, /config heeft een
        # eigen Volgende-knop, /run heeft de runner).
        _NO_AUTO_NEXT = {"/", "/wizard", "/config", "/run", "/output"}
        nxt = nav.next_route(active)
        nxt_label = nav.next_label(active)
        if nxt and active not in _NO_AUTO_NEXT:
            with ui.row().classes("w-full justify-end mt-2"):
                ui.button(
                    nxt_label,
                    icon="arrow_forward",
                    on_click=lambda r=nxt: ui.navigate.to(r),
                ).props("unelevated").style(f"background:{theme.ACCENT};color:#fff;")
