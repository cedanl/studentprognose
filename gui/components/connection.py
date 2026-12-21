"""Iets één keer uitvoeren zodra de browser echt met de pagina verbonden is."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from typing import Any

from nicegui import background_tasks, ui

#: Korte wachttijd (seconden): vlak na het verbinden maakt NiceGUI de
#: tab-opslag nog aan.
_SETTLE_S = 0.1


def run_once_connected(callback: Callable[[], Any], *, delay: float = _SETTLE_S) -> None:
    """Voer ``callback`` één keer uit zodra de browser verbonden is.

    Gebruik dit bij het opbouwen van een pagina in plaats van
    ``ui.timer(..., once=True)``. Zo'n timer wacht op de verbinding, maar gaat
    ook verder als NiceGUI een nooit verbonden pagina opruimt (weggeklikt of
    herladen tijdens het laden). Dat gaf in GlitchTip ``RuntimeError: The
    parent slot of the element has been deleted``. Hier gebeurt er dan niets.

    Valt de verbinding weg vóór de uitvoering, dan volgt een nieuwe poging bij
    de volgende verbinding van dezelfde pagina.

    Args:
        callback: Functie zonder argumenten, gewoon of async.
        delay: Wachttijd in seconden na het verbinden.
    """
    client = ui.context.client
    done = False

    async def _run() -> None:
        nonlocal done
        if done:
            return
        await asyncio.sleep(delay)
        if done or not client.has_socket_connection:
            return
        done = True
        with client:
            result = callback()
            if inspect.isawaitable(result):
                await result

    client.on_connect(_run)
    if client.has_socket_connection:
        background_tasks.create(_run(), name="run_once_connected")
