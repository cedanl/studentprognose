"""Wachtrij voor runs: een maximum aantal tegelijk (issue #350).

Een voorspelling vraagt veel rekenkracht. In hostmodus mogen daarom maar
``max_concurrent`` runs tegelijk draaien; wie daarna komt, wacht op zijn beurt
en ziet zijn plek in de rij. Elke gebruiker kan één run tegelijk hebben
(draaiend of wachtend), zodat niemand de rij voor anderen vol kan zetten.

Lokaal gaat een run niet via de wachtrij en verandert er niets.
Pure asyncio, zonder NiceGUI, zodat het gedrag te testen is.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field


class UserBusyError(RuntimeError):
    """De gebruiker heeft al een run die draait of wacht."""


@dataclass
class _Waiter:
    owner: str
    future: asyncio.Future = field(repr=False)


class RunQueue:
    """Eerlijke (FIFO) wachtrij met een maximum aantal gelijktijdige runs.

    ``max_concurrent=None`` betekent onbeperkt (alleen de regel van één run
    per gebruiker geldt dan).

    Example:
        queue = RunQueue(2)
        if await queue.acquire("anna", on_position=print):
            try:
                ...  # run
            finally:
                queue.release("anna")
    """

    def __init__(self, max_concurrent: int | None) -> None:
        self.max_concurrent = max_concurrent
        self._running: set[str] = set()
        self._waiting: list[_Waiter] = []
        self._callbacks: dict[str, Callable[[int], None]] = {}

    # ── Status ──────────────────────────────────────────────────────────────

    @property
    def running_count(self) -> int:
        """Aantal runs dat nu draait."""
        return len(self._running)

    @property
    def waiting_count(self) -> int:
        """Aantal runs dat wacht."""
        return len(self._waiting)

    def is_busy(self, owner: str) -> bool:
        """True als ``owner`` een run heeft die draait of wacht."""
        return owner in self._running or any(w.owner == owner for w in self._waiting)

    def position(self, owner: str) -> int | None:
        """Plek in de rij (1 = als eerste aan de beurt), of ``None`` als niet wachtend."""
        for i, waiter in enumerate(self._waiting, start=1):
            if waiter.owner == owner:
                return i
        return None

    def _has_room(self) -> bool:
        return self.max_concurrent is None or len(self._running) < self.max_concurrent

    # ── Aanvragen en vrijgeven ──────────────────────────────────────────────

    async def acquire(
        self,
        owner: str,
        *,
        on_position: Callable[[int], None] | None = None,
        cancel: asyncio.Event | None = None,
    ) -> bool:
        """Wacht op een vrije plek.

        Args:
            owner: Gebruiker die de run start.
            on_position: Wordt aangeroepen met de plek in de rij, steeds als die
                verandert (niet als er direct plek is).
            cancel: Als dit event gezet wordt terwijl de run wacht, stopt het
                wachten en geeft de functie ``False``.

        Returns:
            True als de run mag starten (roep daarna altijd :meth:`release` aan);
            False als het wachten is afgebroken.

        Raises:
            UserBusyError: Als ``owner`` al een run heeft die draait of wacht.
        """
        if self.is_busy(owner):
            raise UserBusyError(
                "Je hebt al een run die draait of wacht, bijvoorbeeld in een "
                "ander tabblad. Wacht tot die klaar is, of stop hem eerst."
            )
        if not self._waiting and self._has_room():
            self._running.add(owner)
            return True

        waiter = _Waiter(owner, asyncio.get_running_loop().create_future())
        self._waiting.append(waiter)
        if on_position is not None:
            self._callbacks[owner] = on_position
        self._notify_positions()

        cancel_task = asyncio.ensure_future(cancel.wait()) if cancel is not None else None
        try:
            waits = [waiter.future] + ([cancel_task] if cancel_task else [])
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            self._abandon(waiter)
            raise
        finally:
            if cancel_task is not None:
                cancel_task.cancel()
            self._callbacks.pop(owner, None)

        if waiter.future.done() and not waiter.future.cancelled():
            return True  # plek toegewezen in _wake_next
        self._abandon(waiter)
        return False

    def release(self, owner: str) -> None:
        """Geef de plek van een afgelopen run vrij en laat de volgende starten."""
        self._running.discard(owner)
        self._wake_next()

    # ── Intern ──────────────────────────────────────────────────────────────

    def _abandon(self, waiter: _Waiter) -> None:
        """Haal een wachtende weg; had hij net een plek gekregen, geef die dan door."""
        if waiter in self._waiting:
            self._waiting.remove(waiter)
            waiter.future.cancel()
        elif waiter.future.done() and not waiter.future.cancelled():
            self._running.discard(waiter.owner)
            self._wake_next()
        self._notify_positions()

    def _wake_next(self) -> None:
        while self._waiting and self._has_room():
            waiter = self._waiting.pop(0)
            self._running.add(waiter.owner)
            waiter.future.set_result(True)
        self._notify_positions()

    def _notify_positions(self) -> None:
        for i, waiter in enumerate(self._waiting, start=1):
            callback = self._callbacks.get(waiter.owner)
            if callback is not None:
                try:
                    callback(i)
                except Exception:  # noqa: BLE001 — een UI-fout mag de rij niet breken
                    pass


_QUEUE: RunQueue | None = None


def get_queue() -> RunQueue:
    """De wachtrij van deze server (limiet uit de hostinstellingen)."""
    global _QUEUE
    if _QUEUE is None:
        from gui import hosting

        _QUEUE = RunQueue(hosting.get_config().max_runs)
    return _QUEUE


def reset_queue(queue: RunQueue | None = None) -> None:
    """Vervang de wachtrij (voor tests)."""
    global _QUEUE
    _QUEUE = queue
