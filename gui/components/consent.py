"""Toestemming voor foutmeldingen naar GlitchTip (issue #336), in de GUI.

De GUI vraagt het **zolang er nog geen keuze is gemaakt**, op de eerste
pagina die je in de browser opent (ook vóór er een project gekozen is). De vraag
staat in een balk onderin en blokkeert niets; zonder keuze wordt niets verstuurd.
Na een keuze komt de vraag niet meer terug, ook niet na een "nee": daarna zet je het
aan of uit met de schakelaar linksonder in de zijbalk, en de i-knop ernaast
opent de uitleg opnieuw.

Waar de keuze staat:

* **GUI-breed** in ``app.storage.general`` (blijft bewaard over herstarts),
  als stand van de schakelaar en voor projecten zonder eigen keuze. In de
  gehoste versie (#350) is dit per gebruiker: elke gebruiker kiest zelf
  (zie :func:`gui.state.user_settings`).
* **Per project** in ``error_reporting.consent`` van ``configuration.json``,
  gedeeld met de CLI. Dit is de waarde die het verzenden bepaalt. Opent of
  draait de GUI een project zonder keuze, dan wordt de GUI-keuze daarheen
  overgenomen (:func:`sync_project_consent`). Een keuze via de vraag of de
  schakelaar geldt ook voor het actieve project.

Daarnaast :func:`report_gui_exception`, dat NiceGUI aanroept bij een
onverwachte fout in de GUI zelf.
"""

from __future__ import annotations

import os
from collections.abc import Callable

from nicegui import app, ui

from gui import theme
from gui.components.connection import run_once_connected
from gui.state import STATE, NoActiveUserError, user_settings
from studentprognose.error_reporting import read_consent

#: Sleutel in ``app.storage.general`` voor de GUI-brede keuze.
STORAGE_KEY = "error_reporting_consent"

SENT = [
    "het type fout en een opgeschoonde foutmelding",
    "de plek in de code (bestand, functie, regelnummer)",
    "de versie van studentprognose",
    "het onderdeel (CLI of GUI) en het besturingssysteem",
]
NOT_SENT = [
    "je data of de inhoud van je bestanden",
    "studentgegevens of andere persoonsgegevens uit je data",
    "bestandspaden, gebruikers- of computernaam",
    "je IP-adres en de lijst met geïnstalleerde pakketten",
]
IP_NOTE = (
    "Je IP-adres staat niet in de melding. De server ziet het wel bij het "
    "verbinden, zoals bij elke internetverbinding."
)
WHY = (
    "Dan zien we fouten ook als niemand ze meldt, en lossen we ze sneller op. "
    "Je data gaat nooit mee."
)


def consent_explanation() -> None:
    """Render wat er wel en niet wordt verstuurd, en waarom."""
    ui.label(WHY).classes("text-sm")
    with ui.grid(columns=2).classes("w-full gap-4 mt-2"):
        for title, items, icon, color in (
            ("Wordt verstuurd", SENT, "check_circle", theme.POSITIVE),
            ("Wordt níet verstuurd", NOT_SENT, "block", theme.NEGATIVE),
        ):
            with ui.column().classes("gap-1"):
                ui.label(title).classes("text-sm font-medium")
                for item in items:
                    with ui.row().classes("items-start gap-1.5 no-wrap"):
                        ui.icon(icon).style(f"color: {color}; font-size: 16px;")
                        ui.label(item).classes("text-xs").style(f"color: {theme.MUTED};")
    ui.label(IP_NOTE).classes("text-xs mt-2").style(f"color: {theme.MUTED};")
    ui.label(
        "Je kunt dit altijd wijzigen met de schakelaar Foutmeldingen delen "
        "linksonder in de zijbalk; via de i-knop daarnaast open je deze uitleg weer."
    ).classes("text-xs mt-2").style(f"color: {theme.MUTED};")


def gui_choice(storage: dict) -> bool | None:
    """Lees de GUI-brede keuze uit ``app.storage.general`` (of een testdict)."""
    value = storage.get(STORAGE_KEY)
    return value if isinstance(value, bool) else None


def sync_project_consent(config_path: str | None, choice: bool | None) -> bool:
    """Neem de GUI-keuze over in een project dat zelf nog geen keuze heeft.

    Args:
        config_path: ``configuration.json`` van het project, of ``None``.
        choice: De GUI-brede keuze, of ``None`` als die er (nog) niet is.

    Returns:
        True als de keuze naar het project is geschreven.
    """
    from studentprognose.error_reporting import read_consent, save_consent

    if choice is None or not config_path or not os.path.isfile(config_path):
        return False
    if read_consent(config_path) is not None:
        return False
    try:
        save_consent(config_path, choice)
    except (OSError, ValueError):
        return False
    return True


def sync_active_project() -> None:
    """Neem de GUI-keuze over in het actieve project (zie :func:`sync_project_consent`)."""
    sync_project_consent(STATE.config_path, gui_choice(user_settings()))


def remember_choice(choice: bool) -> None:
    """Sla een expliciete keuze GUI-breed op (dialoog of schakelaar)."""
    user_settings()[STORAGE_KEY] = bool(choice)


def current_choice(config_path: str | None, storage: dict) -> bool:
    """De keuze die de schakelaar in de zijbalk toont.

    Een eigen keuze van het actieve project gaat voor; anders de GUI-keuze.
    Geen keuze = uit (er wordt dan ook niets verstuurd).
    """
    from studentprognose.error_reporting import read_consent

    if config_path and os.path.isfile(config_path):
        project = read_consent(config_path)
        if project is not None:
            return project
    return gui_choice(storage) is True


def set_choice(config_path: str | None, choice: bool) -> bool:
    """Zet de keuze vanuit de zijbalk: GUI-breed én in het actieve project.

    Anders dan :func:`sync_project_consent` overschrijft dit een bestaande
    projectkeuze: de gebruiker kiest hier expliciet.

    Returns:
        True als de keuze (ook) in het project is opgeslagen.
    """
    from studentprognose.error_reporting import save_consent

    remember_choice(choice)
    if not config_path or not os.path.isfile(config_path):
        return False
    try:
        save_consent(config_path, choice)
    except (OSError, ValueError):
        return False
    return True


#: Sleutel in ``app.storage.tab``: is de vraag in dit browsertabblad getoond?
#: Voorkomt dat de vraag binnen één tabblad bij elke pagina opnieuw opent.
TAB_ASKED_KEY = "error_reporting_asked"


def should_ask_in_tab(storage: dict, tab_storage: dict) -> bool:
    """True als de vraag bij het openen getoond moet worden.

    Alleen zolang er nog geen GUI-brede keuze is: na ja of nee komt de vraag
    niet meer terug (wijzigen kan met de schakelaar). Binnen één tabblad
    hooguit één keer.

    Args:
        storage: ``app.storage.general`` (of een testdict).
        tab_storage: ``app.storage.tab`` (of een testdict).
    """
    return gui_choice(storage) is None and not tab_storage.get(TAB_ASKED_KEY)


def mark_asked_in_tab(tab_storage: dict) -> None:
    """Onthoud dat de vraag in dit browsertabblad is getoond."""
    tab_storage[TAB_ASKED_KEY] = True


def open_consent_dialog(
    active: str,
    *,
    on_choice: Callable[[bool], None] | None = None,
) -> None:
    """Toon de vraag over foutmeldingen, met uitleg en de knoppen ja/nee.

    Args:
        active: Route van de huidige pagina (op ``/config`` herlaadt de pagina
            na een keuze, zodat de automatisch opslaande editor de nieuwe
            waarde inleest i.p.v. hem te overschrijven).
        on_choice: Wordt na een keuze aangeroepen (bijv. om de schakelaar bij
            te werken).
    """
    path = STATE.config_path if STATE.is_initialised else None
    current = current_choice(path, user_settings())
    known = gui_choice(user_settings()) is not None or (
        path is not None and read_consent(path) is not None
    )

    with ui.dialog() as dialog, ui.card().classes("w-[38rem] max-w-full"):
        with ui.row().classes("w-full items-center gap-2 no-wrap"):
            ui.icon("bug_report").style(f"color: {theme.ACCENT}; font-size: 26px;")
            ui.label("Help ons studentprognose te verbeteren").classes(
                "text-lg font-medium"
            )
            ui.space()
            ui.button(icon="close", on_click=dialog.close).props(
                'flat round dense color=grey-7 aria-label="Sluiten"'
            )
        ui.label(
            "Mogen we een technische foutmelding ontvangen als de tool vastloopt?"
        ).classes("text-sm font-medium")
        consent_explanation()
        if known:
            ui.label(
                f"Nu staat foutmeldingen delen {'aan' if current else 'uit'}."
            ).classes("text-xs font-medium mt-1")

        def _choose(choice: bool) -> None:
            dialog.close()
            _save_choice(choice, active, on_choice)

        with ui.row().classes("w-full justify-end gap-2 mt-4"):
            ui.button("Nee, niet delen", on_click=lambda: _choose(False)).props(
                "flat color=grey-8"
            )
            ui.button(
                "Ja, deel foutmeldingen", icon="check", on_click=lambda: _choose(True)
            ).props("unelevated color=accent")
    dialog.open()


def _save_choice(
    choice: bool, active: str, on_choice: Callable[[bool], None] | None
) -> None:
    """Bewaar een ja/nee uit de balk of het venster en bevestig die."""
    set_choice(STATE.config_path if STATE.is_initialised else None, choice)
    ui.notify(
        "Dank je! Foutmeldingen delen staat aan." if choice
        else "Foutmeldingen delen staat uit.",
        type="positive" if choice else "info",
    )
    if on_choice is not None:
        on_choice(choice)
    if active == "/config":
        ui.navigate.reload()


def show_consent_bar(active: str, *, on_choice: Callable[[bool], None]) -> None:
    """Vraag onderin het scherm om toestemming, zonder de pagina te blokkeren.

    Zolang de gebruiker niets kiest, wordt er niets verstuurd. Beide antwoorden
    zijn even groot; de volledige uitleg staat achter *Wat wordt er gedeeld?*.

    Args:
        active: Route van de huidige pagina.
        on_choice: Wordt na een keuze aangeroepen.
    """
    with (
        ui.row()
        .classes("fixed items-center gap-x-4 gap-y-2 px-5 py-3")
        .props('role=region aria-label="Foutmeldingen delen"')
        .style(
            "left:50%; transform:translateX(-50%); bottom:16px; z-index:3000;"
            "width:max-content; max-width:calc(100vw - 32px); background:#fff;"
            "border-radius:20px; box-shadow:0 12px 40px rgba(20,24,60,.2);"
            f"border:1px solid {theme.LINE};"
        )
    ) as bar:

        def _choose(choice: bool) -> None:
            bar.set_visibility(False)
            _save_choice(choice, active, on_choice)

        def _explained(choice: bool) -> None:
            bar.set_visibility(False)
            on_choice(choice)

        with ui.column().classes("gap-0"):
            ui.label("Mogen we een foutmelding ontvangen als de tool vastloopt?").classes(
                "text-sm font-semibold"
            )
            ui.label("Je data gaat nooit mee.").classes("text-xs").style(
                f"color:{theme.MUTED}"
            )
        with ui.row().classes("items-center gap-2"):
            ui.button(
                "Wat wordt er gedeeld?",
                on_click=lambda: open_consent_dialog(active, on_choice=_explained),
            ).props("flat dense")
            ui.button("Nee, niet delen", on_click=lambda: _choose(False)).props(
                "outline dense"
            )
            ui.button("Ja, delen", on_click=lambda: _choose(True)).props("outline dense")


def consent_toggle(active: str) -> None:
    """Schakelaar *Foutmeldingen delen* met i-knop, onderaan de zijbalk.

    Zolang er nog geen keuze is, verschijnt hier ook de vraag
    (:func:`show_consent_bar`), op de eerste pagina die je opent.

    Args:
        active: Route van de huidige pagina.
    """
    path = STATE.config_path if STATE.is_initialised else None
    # Zet een keuze uit de dialoog de schakelaar om, dan mag die wijziging
    # niet nóg eens als klik van de gebruiker worden verwerkt.
    syncing = {"on": False}

    with ui.row().classes("w-full items-center no-wrap gap-1 px-3"):
        ui.icon("bug_report").style("color: #9e9e9e; font-size: 18px;")
        switch = ui.switch(
            "Foutmeldingen delen", value=current_choice(path, user_settings())
        ).props("dense color=accent").classes("text-sm").style("color: #757575;")

        def _set_switch(choice: bool) -> None:
            syncing["on"] = True
            switch.set_value(choice)
            syncing["on"] = False

        ui.button(
            icon="info_outline",
            on_click=lambda: open_consent_dialog(
                active, on_choice=_set_switch
            ),
        ).props("flat round dense size=sm color=grey-7").tooltip(
            "Wat wordt er gedeeld?"
        )

    def _on_change(e) -> None:
        if syncing["on"]:
            return
        set_choice(STATE.config_path if STATE.is_initialised else None, bool(e.value))
        ui.notify(
            "Foutmeldingen delen staat aan. Dank je!" if e.value
            else "Foutmeldingen delen staat uit.",
            type="positive" if e.value else "info",
        )
        if active == "/config":
            ui.navigate.reload()

    switch.on_value_change(_on_change)

    def _ask_once_per_tab() -> None:
        # Hier is de browser verbonden, dus app.storage.tab is beschikbaar.
        if should_ask_in_tab(user_settings(), app.storage.tab):
            mark_asked_in_tab(app.storage.tab)
            show_consent_bar(active, on_choice=_set_switch)

    # Pas als de browser verbonden is: tab-opslag bestaat pas dan, en een losse
    # HTTP-aanvraag telt zo niet mee.
    run_once_connected(_ask_once_per_tab)


def report_gui_exception(exc: BaseException) -> None:
    """Meld een onverwachte GUI-fout aan GlitchTip (alleen met toestemming)."""
    from studentprognose.error_reporting import report_exception

    try:
        config_path = STATE.config_path
    except NoActiveUserError:
        # Gehost, buiten een gebruikerssessie: geen project, dus geen
        # toestemming bekend en niets versturen.
        config_path = None
    report_exception(exc, config_path=config_path, component="gui")
