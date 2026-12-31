"""NiceGUI entry point + routing voor de studentprognose-GUI.

Start de webapp op ``localhost:8080``. De app is een schil rond de CLI: elke
pagina bouwt een ``studentprognose``-commando en voert dat via een subprocess uit
(zie :mod:`gui.components.log_stream`). De GUI importeert geen pipeline-interne
modules.

Met ``STUDENTPROGNOSE_GUI_MODE=hosted`` draait dezelfde app als webapp voor
meerdere gebruikers, met inloggen en een eigen opslagplek per gebruiker
(issue #350, zie :mod:`gui.hosting`).
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys

from fastapi import File, HTTPException, Query, Request, Response, UploadFile
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import FileResponse
from nicegui import Client, app, ui

from gui import demo, hosting

#: Poort waarop de GUI lokaal draait. Vast, zodat de gedocumenteerde URL klopt.
PORT = hosting.DEFAULT_PORT

#: Hoe vaak (seconden) de hostmodus verlopen projecten opruimt.
CLEANUP_INTERVAL_S = 3600

logger = logging.getLogger(__name__)

#: Achtergrondtaken van de hostmodus (opruimen), zodat ze blijven bestaan.
_BACKGROUND_TASKS: set[asyncio.Task] = set()

#: Map met huisstijl-assets (logo, hero, favicon), geserveerd op ``/gui-assets``.
ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")
ASSETS_URL = "/gui-assets"


@app.post("/api/upload-telbestand")
async def _api_upload_telbestand(
    file: UploadFile = File(...),
    project_dir: str = Query(...),
) -> dict:
    """Verwerk één telbestand-CSV (voor de map-uploadmodus in de wizard).

    Beveiliging: lokaal luistert dit endpoint op localhost en heeft het geen
    auth, dus het is bereikbaar voor een cross-origin POST (CSRF) vanuit een
    kwaadaardige site in de browser van de gebruiker. Daarom schrijven we
    **alleen** binnen het server-side actieve project (``STATE.project_dir``)
    en negeren we de door de client opgegeven ``project_dir`` als die niet
    exact daarmee overeenkomt. De bestandsnaam wordt bovendien gesaneerd in
    :func:`save_and_validate_telbestand` (padtraversal), zodat een write nooit
    buiten ``telbestanden/`` kan landen.

    In hostmodus (#350) komt hier alleen een ingelogde gebruiker (zie
    :mod:`gui.auth`), is ``STATE`` de state van díe gebruiker en geldt een
    maximale uploadgrootte.
    """
    from gui.data_upload import save_and_validate_telbestand
    from gui.state import STATE, NoActiveUserError

    try:
        active = STATE.project_dir
    except NoActiveUserError as exc:
        raise HTTPException(status_code=401, detail="Niet ingelogd.") from exc
    if active is None or os.path.realpath(project_dir) != os.path.realpath(active):
        raise HTTPException(status_code=403, detail="Onbekende of inactieve projectmap.")
    if not file.filename:
        raise HTTPException(status_code=400, detail="Geen bestandsnaam ontvangen.")

    limit = hosting.get_config().max_upload_bytes
    content = await file.read() if limit is None else await file.read(limit + 1)
    if limit is not None and len(content) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"Bestand is groter dan {hosting.get_config().max_upload_mb} MB.",
        )
    result = await asyncio.to_thread(
        save_and_validate_telbestand, active, file.filename, content
    )
    return {
        "filename": result.filename,
        "status": result.status.value,
        "hard_errors": result.hard_errors,
        "soft_errors": result.soft_errors,
        "warnings": result.warnings,
        "row_count": result.row_count,
        "actual_columns": result.actual_columns,
        "missing_required": result.missing_required,
    }


@app.get("/project-dashboards/{rel_path:path}")
async def _serve_dashboard(rel_path: str) -> FileResponse:
    """Serveer een gegenereerd dashboard uit het actieve project.

    Alleen ``.html`` binnen ``<project>/data/output/visualisations`` (zie
    :func:`gui.results_io.resolve_dashboard`), zodat de route geen willekeurige
    bestanden van de schijf kan uitlezen.
    """
    from gui import results_io
    from gui.state import STATE, NoActiveUserError

    try:
        output_dir = STATE.output_dir
    except NoActiveUserError as exc:
        raise HTTPException(status_code=401, detail="Niet ingelogd.") from exc
    if output_dir is None:
        raise HTTPException(status_code=404, detail="Geen actief project.")
    path = results_io.resolve_dashboard(output_dir, rel_path)
    if path is None:
        raise HTTPException(status_code=404, detail="Dashboard niet gevonden.")
    # Elke run schrijft naar dezelfde bestandsnaam. Zonder deze kop toont de browser na
    # een nieuwe run soms nog het vorige dashboard.
    return FileResponse(path, media_type="text/html", headers={"Cache-Control": "no-store"})


@app.exception_handler(404)
async def _not_found(request: Request, exc: Exception) -> Response:
    """Nederlandse pagina voor een onbekend adres, met een weg terug.

    Bestanden en API-routes houden hun gewone foutantwoord.
    """
    if request.scope.get("endpoint") is not None and not request.scope.get("nicegui_page_path"):
        return await http_exception_handler(request, exc)
    with Client(ui.page(""), request=request) as client:
        from gui.components import style
        from gui.components.states import empty_state

        style.apply()
        ui.page_title("Pagina niet gevonden · Studentprognose")
        with ui.column().classes("w-full min-h-screen items-center justify-center p-6"):
            empty_state(
                icon="search",
                title="Deze pagina bestaat niet",
                message="Misschien is de link verouderd of zit er een typefout in het adres.",
                action_label="Naar de startpagina",
                on_action=lambda: ui.navigate.to("/"),
            )
    return client.build_response(request, 404)


def _register_pages() -> None:
    """Registreer alle paginaroutes.

    Elke pagina leeft in :mod:`gui.pages` en registreert zichzelf via een
    ``create()``-functie. Zo blijft dit bestand een dunne router en groeit het
    niet mee met elke feature-issue.
    """
    from gui.pages import (
        benchmark,
        config_page,
        feedback,
        game,
        home,
        methodology,
        output,
        programme_sheet,
        run,
        samen_landelijk,
        samen_spiegel,
        samen_verzoek,
        wizard,
    )

    home.create()
    wizard.create()
    config_page.create()
    run.create()
    output.create()
    benchmark.create()
    methodology.create()
    game.create()
    programme_sheet.create()
    samen_spiegel.create()
    samen_landelijk.create()
    samen_verzoek.create()
    feedback.create()


def _cleanup_once(config: hosting.HostingConfig) -> None:
    """Ruim projecten op die langer dan de bewaartermijn niet zijn gebruikt."""
    from gui.state import REGISTRY

    assert config.data_dir is not None
    removed = hosting.cleanup_expired(
        config.data_dir, config.retention_days, keep=REGISTRY.active_projects()
    )
    if removed:
        REGISTRY.forget_removed(removed)
        logger.info("Bewaartermijn verstreken: %d map(pen) opgeruimd.", len(removed))


async def _cleanup_loop(config: hosting.HostingConfig) -> None:
    """Ruim bij het starten en daarna elk uur verlopen projecten op."""
    while True:
        try:
            await asyncio.to_thread(_cleanup_once, config)
        except Exception:  # noqa: BLE001 — opruimen mag de server nooit stoppen
            logger.exception("Opruimen van verlopen projecten mislukt.")
        await asyncio.sleep(CLEANUP_INTERVAL_S)


def _setup_hosting(config: hosting.HostingConfig) -> dict:
    """Richt de hostmodus in en geef de extra argumenten voor ``ui.run``."""
    from gui import auth

    assert config.data_dir is not None and config.storage_secret is not None
    os.makedirs(config.data_dir, exist_ok=True)
    if config.auth == "none":
        logger.warning(
            "Hostmodus zonder inloggen: iedereen met de link kan de app "
            "gebruiken. Elke browser krijgt een eigen werkruimte. Gebruik alleen "
            "demo- of synthetische data."
        )
    if config.auth == "header" and config.proxy_secret is None:
        logger.warning(
            "Inloggen via header zonder %s: zorg dat de app alleen via de "
            "proxy bereikbaar is, anders kan iemand zich als elke gebruiker "
            "voordoen.",
            hosting.ENV_PROXY_SECRET,
        )
    auth.install(app, config)

    @app.on_startup
    async def _start_cleanup() -> None:
        # Referentie bewaren: een losse taak kan anders worden opgeruimd.
        _BACKGROUND_TASKS.add(asyncio.create_task(_cleanup_loop(config)))
        _BACKGROUND_TASKS.add(asyncio.create_task(demo.prepare()))

    @app.on_shutdown
    async def _stop_background() -> None:
        for task in _BACKGROUND_TASKS:
            task.cancel()
        await asyncio.gather(*_BACKGROUND_TASKS, return_exceptions=True)

    return {
        "storage_secret": config.storage_secret,
        "session_middleware_kwargs": auth.session_middleware_kwargs(config),
        "uvicorn_logging_level": "info",
    }


def main() -> None:
    """Registreer de pagina's en start de NiceGUI-server.

    Het thema (``ui.colors``) wordt per pagina toegepast in
    :func:`gui.components.layout.page_shell`. In de globale scope aanroepen zou
    NiceGUI's script-mode triggeren en botsen met ``@ui.page``.

    Zonder hostinstellingen draait de app lokaal, precies zoals altijd. Met een
    ongeldige hostconfiguratie start de app niet (exitcode 2), in plaats van
    onveilig te draaien.
    """
    try:
        config = hosting.get_config()
    except hosting.HostingConfigError as exc:
        print(f"Studentprognose-GUI start niet: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    app.add_static_files(ASSETS_URL, ASSETS_DIR)
    # Onverwachte GUI-fouten naar GlitchTip, alleen met toestemming (#336).
    from gui.components.consent import report_gui_exception

    app.on_exception(report_gui_exception)
    extra: dict = {"uvicorn_logging_level": "debug"}
    if config.hosted:
        extra = _setup_hosting(config)
    _register_pages()
    ui.run(
        title="Studentprognose",
        language="nl",
        host=config.host,
        port=config.port,
        reload=False,
        show=False,
        favicon=os.path.join(ASSETS_DIR, "favicon.svg"),
        **extra,
    )


# NiceGUI draait onder `python -m gui` in het hoofdproces (__main__) en, met
# reload, in een subprocess (__mp_main__). Beide moeten de pagina's registreren.
if __name__ in {"__main__", "__mp_main__"}:
    main()
