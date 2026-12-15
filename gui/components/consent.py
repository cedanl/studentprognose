"""Toestemming voor foutmeldingen naar GlitchTip (issue #336), in de GUI.

De GUI vraagt het **direct bij de start**, op de eerste pagina die opent en
nog vóór er een project gekozen is. De gebruiker moet ja of nee kiezen (de
vraag is niet weg te klikken); zonder keuze wordt niets verstuurd.

Waar de keuze staat:

* **GUI-breed** in ``app.storage.general`` (blijft bewaard over herstarts),
  zodat de vraag niet bij elke start terugkomt.
* **Per project** in ``error_reporting.consent`` van ``configuration.json``,
  gedeeld met de CLI. Dit is de waarde die het verzenden bepaalt. Opent of
  draait de GUI een project zonder keuze, dan wordt de GUI-keuze daarheen
  overgenomen (:func:`sync_project_consent`). Een project dat al een eigen
  keuze heeft (bijv. via ``studentprognose --foutmeldingen``), houdt die.

Daarnaast :func:`report_gui_exception`, dat NiceGUI aanroept bij een
onverwachte fout in de GUI zelf.
"""

from __future__ import annotations

import os

from nicegui import app, ui

from gui import theme
from gui.state import STATE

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
    "studentgegevens of andere persoonsgegevens",
    "bestandspaden, gebruikers- of computernaam",
    "de lijst met geïnstalleerde pakketten",
]
WHY = (
    "Als studentprognose vastloopt, horen we dat nu alleen als iemand het meldt. "
    "Met je toestemming komt een technische foutmelding automatisch binnen bij "
    "de GlitchTip-dienst van CEDA. Daarmee help je ons enorm: we zien fouten "
    "die anders onopgemerkt blijven en kunnen ze sneller oplossen, ook voor "
    "andere instellingen."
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
    ui.label(
        "Je keuze geldt voor de projecten die je in de GUI opent en nog geen keuze "
        "hebben, en daarna ook voor de CLI in dat project. Je kunt hem altijd "
        "wijzigen onder Configuratie → Geavanceerd → Foutmeldingen delen."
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
    sync_project_consent(STATE.config_path, gui_choice(app.storage.general))


def remember_choice(choice: bool) -> None:
    """Sla een expliciete keuze GUI-breed op (dialoog of schakelaar)."""
    app.storage.general[STORAGE_KEY] = bool(choice)


def should_ask(storage: dict) -> bool:
    """True zolang de GUI nog geen keuze kent: dan vraagt elke pagina het."""
    return gui_choice(storage) is None


def maybe_show_consent_dialog(active: str) -> None:
    """Vraag bij de start van de GUI om toestemming, als die nog onbekend is.

    De dialoog is niet weg te klikken: de gebruiker kiest ja of nee. Op
    ``/config`` laadt de pagina na de keuze opnieuw, zodat de (automatisch
    opslaande) editor de nieuwe waarde inleest i.p.v. hem te overschrijven.

    Args:
        active: Route van de huidige pagina.
    """
    if not should_ask(app.storage.general):
        sync_active_project()
        return

    with ui.dialog().props("persistent") as dialog, ui.card().classes(
        "w-[38rem] max-w-full"
    ):
        with ui.row().classes("items-center gap-2"):
            ui.icon("bug_report").style(f"color: {theme.ACCENT}; font-size: 26px;")
            ui.label("Help ons studentprognose te verbeteren").classes(
                "text-lg font-medium"
            )
        ui.label("Mogen we technische foutmeldingen ontvangen als de tool vastloopt?").classes(
            "text-sm font-medium"
        )
        consent_explanation()

        def _choose(choice: bool) -> None:
            remember_choice(choice)
            sync_active_project()
            dialog.close()
            ui.notify(
                "Dank je! Foutmeldingen delen staat aan." if choice
                else "Er worden geen foutmeldingen gedeeld.",
                type="positive" if choice else "info",
            )
            if active == "/config":
                ui.navigate.reload()

        with ui.row().classes("w-full justify-end gap-2 mt-4"):
            ui.button("Nee, niet delen", on_click=lambda: _choose(False)).props(
                "flat color=grey-8"
            )
            ui.button(
                "Ja, deel foutmeldingen", icon="check", on_click=lambda: _choose(True)
            ).props("unelevated color=accent")
    dialog.open()


def report_gui_exception(exc: BaseException) -> None:
    """Meld een onverwachte GUI-fout aan GlitchTip (alleen met toestemming)."""
    from studentprognose.error_reporting import report_exception

    report_exception(exc, config_path=STATE.config_path, component="gui")
