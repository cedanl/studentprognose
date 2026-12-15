"""Toestemming voor foutmeldingen naar GlitchTip (issue #336), in de GUI.

Twee ingangen, beide op dezelfde projectkeuze (``error_reporting.consent`` in
``configuration/configuration.json``, gedeeld met de CLI):

* :func:`maybe_show_consent_dialog` — een eenmalige vraag zodra een project
  zonder keuze actief is. Sluit je de vraag zonder te kiezen, dan wordt er niets
  verstuurd en volgt de vraag pas in een volgende sessie opnieuw.
* :func:`consent_explanation` — dezelfde uitleg, ook gebruikt naast de
  schakelaar op de configuratiepagina.

Daarnaast :func:`report_gui_exception`, dat NiceGUI aanroept bij een
onverwachte fout in de GUI zelf.
"""

from __future__ import annotations

from nicegui import ui

from gui import theme
from gui.state import STATE

#: Projecten waarvoor de vraag deze sessie al getoond is (niet opnieuw zeuren).
_ASKED_THIS_SESSION: set[str] = set()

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
    "de GlitchTip-dienst van CEDA, zodat we fouten sneller zien en oplossen."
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
        "Je keuze geldt voor dit project, in de GUI én de CLI. Je kunt hem altijd "
        "wijzigen onder Configuratie → Geavanceerd → Foutmeldingen delen."
    ).classes("text-xs mt-2").style(f"color: {theme.MUTED};")


def _save(choice: bool) -> bool:
    from studentprognose.error_reporting import save_consent

    path = STATE.config_path
    if path is None:
        return False
    try:
        save_consent(path, choice)
    except (OSError, ValueError) as exc:
        ui.notify(f"Je keuze kon niet worden opgeslagen: {exc}", type="negative")
        return False
    return True


def should_ask(active: str, config_path: str | None) -> bool:
    """Bepaal of de toestemmingsvraag nu getoond moet worden.

    Args:
        active: Route van de huidige pagina.
        config_path: Configuratiebestand van het actieve project, of ``None``
            als er geen (geïnitialiseerd) project is.

    Returns:
        True als er een project is zonder keuze, de vraag deze sessie nog niet
        getoond is en de pagina niet ``/config`` is.
    """
    from studentprognose.error_reporting import read_consent

    if active == "/config" or config_path is None:
        return False
    if config_path in _ASKED_THIS_SESSION:
        return False
    return read_consent(config_path) is None


def maybe_show_consent_dialog(active: str) -> None:
    """Toon de toestemmingsvraag als het actieve project nog geen keuze heeft.

    Niet op ``/config``: daar staat de schakelaar zelf, en die pagina bewaart
    de configuratie automatisch (een keuze uit de dialoog zou daar door een
    oudere kopie overschreven kunnen worden).

    Args:
        active: Route van de huidige pagina.
    """
    if not should_ask(active, STATE.config_path if STATE.is_initialised else None):
        return
    _ASKED_THIS_SESSION.add(STATE.config_path)

    with ui.dialog() as dialog, ui.card().classes("w-[36rem] max-w-full"):
        with ui.row().classes("items-center gap-2"):
            ui.icon("bug_report").style(f"color: {theme.ACCENT}; font-size: 24px;")
            ui.label("Foutmeldingen delen met CEDA?").classes("text-lg font-medium")
        consent_explanation()

        def _choose(choice: bool) -> None:
            if _save(choice):
                ui.notify(
                    "Foutmeldingen delen staat aan." if choice
                    else "Er worden geen foutmeldingen gedeeld.",
                    type="positive" if choice else "info",
                )
            dialog.close()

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
