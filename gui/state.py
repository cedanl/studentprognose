"""Applicatiestate voor de GUI: per gebruiker.

Bewust minimaal: één dataclass die het gekozen project (werkmap) en de afgeleide
paden bijhoudt. Pagina's lezen en schrijven via :data:`STATE`, zodat de wizard,
configuratie-editor en runner naar hetzelfde project verwijzen.

Lokaal is er één gebruiker en dus één state. In hostmodus (issue #350) heeft
elke ingelogde gebruiker een eigen state: :data:`STATE` verwijst dan steeds
naar de state van wie de pagina of actie uitvoert, zodat gelijktijdige
gebruikers elkaars project, configuratie en resultaten niet zien.
"""

from __future__ import annotations

import glob
import os
import threading
import time
from collections.abc import MutableMapping
from dataclasses import dataclass


@dataclass
class AppState:
    """Sessiestate: welke projectmap is actief en waar liggen de bestanden.

    Attributes:
        project_dir: Absolute werkmap van het gekozen project (de map waarin
            ``studentprognose init`` de structuur heeft aangemaakt). ``None`` tot
            de gebruiker een project kiest of aanmaakt.
        wizard_mode: Modus gekozen in wizard-stap 4 (``"cumulative"``,
            ``"individual"``, ``"both"`` of ``"cwf"``). ``None`` als de wizard nog niet
            doorlopen is. Wordt door de run-pagina als standaardwaarde gebruikt.
        config_saved: True zodra de gebruiker de configuratie deze sessie heeft
            opgeslagen. Voedt de "afgerond"-markering van stap 2 in de zijbalk;
            een gedraaide voorspelling (:attr:`has_output`) impliceert dit ook.
        demo_dir: Projectmap van de laatst voltooide demo. Is dit het actieve
            project, dan toont Resultaten een paar vervolgstappen (#355).
    """

    project_dir: str | None = None
    wizard_mode: str | None = None
    config_saved: bool = False
    demo_dir: str | None = None
    #: Hostmodus: de map waarbinnen ``project_dir`` moet liggen (``None`` lokaal).
    root: str | None = None

    def __setattr__(self, name: str, value) -> None:
        # Vangnet voor de hostmodus: een project buiten de eigen opslagplek
        # kan nooit actief worden, ook niet door een fout elders in de GUI.
        if name == "project_dir" and value is not None:
            root = getattr(self, "root", None)
            if root is not None:
                from gui.hosting import is_within

                if not is_within(value, root):
                    raise PermissionError(
                        "Deze projectmap ligt buiten je eigen opslagplek."
                    )
        super().__setattr__(name, value)

    def __post_init__(self) -> None:
        # Ook bij AppState(project_dir=..., root=...) het vangnet toepassen.
        if self.project_dir is not None:
            self.project_dir = self.project_dir

    # --- Afgeleide paden (relatief aan project_dir) ----------------------------

    @property
    def config_path(self) -> str | None:
        """Pad naar ``configuration/configuration.json`` in het project."""
        if self.project_dir is None:
            return None
        return os.path.join(self.project_dir, "configuration", "configuration.json")

    @property
    def filtering_path(self) -> str | None:
        """Pad naar ``configuration/filtering/base.json`` in het project."""
        if self.project_dir is None:
            return None
        return os.path.join(self.project_dir, "configuration", "filtering", "base.json")

    @property
    def output_dir(self) -> str | None:
        """Pad naar ``data/output`` in het project."""
        if self.project_dir is None:
            return None
        return os.path.join(self.project_dir, "data", "output")

    @property
    def is_initialised(self) -> bool:
        """True als het gekozen project een geldige configuratie bevat."""
        return self.config_path is not None and os.path.isfile(self.config_path)

    @property
    def is_demo(self) -> bool:
        """True als het actieve project met "Probeer direct met demodata" is gemaakt."""
        return self.project_dir is not None and self.project_dir == self.demo_dir

    @property
    def has_output(self) -> bool:
        """True als er minstens één definitief outputbestand in het project staat.

        Bepaalt of de stappen "Uitvoeren" en "Resultaten" als afgerond gelden:
        een gedraaide voorspelling laat een ``output_*.xlsx`` in ``data/output``
        achter (prelim-/testbestanden tellen niet mee).
        """
        if self.output_dir is None or not os.path.isdir(self.output_dir):
            return False
        for path in glob.glob(os.path.join(self.output_dir, "output_*.xlsx")):
            name = os.path.basename(path)
            if name.startswith("output_prelim") or "_ci_test" in name:
                continue
            if os.path.getsize(path) == 0:
                # Restant van een mislukte run (#322): geen echte output.
                continue
            return True
        return False


class NoActiveUserError(RuntimeError):
    """In hostmodus is er geen ingelogde gebruiker bij deze actie."""


#: Sleutels in de gebruikersinstellingen waarmee de state een herstart overleeft.
_PERSISTED = ("project_dir", "wizard_mode", "demo_dir")
_SETTINGS_KEY = "active_state"

#: Boven dit aantal states in het geheugen worden states zonder project vergeten.
MAX_CACHED_STATES = 5000

#: Hoe vaak (seconden) het laatste gebruik van een project op schijf komt.
MARK_USED_INTERVAL_S = 600
#: Zo lang (seconden) na het laatste gebruik geldt een project als actief.
ACTIVE_WINDOW_S = 3600


class _StateRegistry:
    """Houdt de state per gebruiker bij (lokaal: één state)."""

    def __init__(self) -> None:
        self._local = AppState()
        self._users: dict[str, AppState] = {}
        #: Laatste gebruik per gebruiker, en wanneer dat op schijf is gezet.
        self._seen: dict[str, float] = {}
        self._marked: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()

    def for_user(self, username: str | None) -> AppState:
        """De state van ``username``; ``None`` lokaal geeft de enige state."""
        from gui import hosting

        if not hosting.is_hosted():
            return self._local
        if username is None:
            raise NoActiveUserError("Geen ingelogde gebruiker bij deze actie.")
        with self._lock:
            state = self._users.get(username)
            if state is None:
                if len(self._users) >= MAX_CACHED_STATES:
                    self._evict_idle()
                state = self._restore(username)
                self._users[username] = state
            self._note_use(username, state)
            return state

    def _note_use(self, username: str, state: AppState) -> None:
        """Houd het laatste gebruik bij, voor de bewaartermijn (met lock)."""
        now = time.time()
        self._seen[username] = now
        project = state.project_dir
        if project is None:
            return
        marked_project, marked_at = self._marked.get(username, ("", 0.0))
        if marked_project != project or now - marked_at >= MARK_USED_INTERVAL_S:
            from gui import hosting

            hosting.mark_project_used(project)
            self._marked[username] = (project, now)

    def _evict_idle(self) -> None:
        """Vergeet states zonder actief project (die zijn uit opslag te herstellen).

        Zonder inloggen maakt elke nieuwe browser een state aan; zo blijft het
        geheugen begrensd, ook als heel veel browsers alleen de startpagina openen.
        """
        for name in [n for n, st in self._users.items() if st.project_dir is None]:
            self._drop(name)

    def _drop(self, username: str) -> None:
        self._users.pop(username, None)
        self._seen.pop(username, None)
        self._marked.pop(username, None)

    @staticmethod
    def _restore(username: str) -> AppState:
        """Nieuwe state voor een gebruiker, met het laatst actieve project."""
        from gui import hosting

        # Map pas aanmaken bij het eerste project (zie projects_root).
        root = hosting.projects_root(username, create=False)
        state = AppState(root=root)
        saved = hosting.settings_for(username).get(_SETTINGS_KEY) or {}
        project = saved.get("project_dir")
        if isinstance(project, str) and os.path.isdir(project) and hosting.is_within(project, root):
            state.project_dir = project
        mode = saved.get("wizard_mode")
        if isinstance(mode, str):
            state.wizard_mode = mode
        demo = saved.get("demo_dir")
        if isinstance(demo, str):
            state.demo_dir = demo
        return state

    def forget(self, username: str) -> None:
        """Vergeet de state van een gebruiker (bijv. na het verwijderen van de data)."""
        with self._lock:
            self._drop(username)

    def active_projects(self, now: float | None = None) -> set[str]:
        """Projectmappen die het afgelopen uur zijn gebruikt (niet opruimen).

        Alleen "staat nog in het geheugen" is niet genoeg: dan zou een project
        van iemand die nooit terugkomt blijven staan zolang de server draait.
        """
        now = time.time() if now is None else now
        with self._lock:
            return {
                state.project_dir
                for name, state in self._users.items()
                if state.project_dir and now - self._seen.get(name, 0.0) < ACTIVE_WINDOW_S
            }

    def forget_removed(self, removed: list[str]) -> None:
        """Vergeet states waarvan het actieve project net is opgeruimd."""
        gone = set(removed)
        with self._lock:
            for name in [n for n, s in self._users.items() if s.project_dir in gone]:
                self._drop(name)


REGISTRY = _StateRegistry()


def current_state() -> AppState:
    """De state van de huidige gebruiker (lokaal: de enige state).

    Raises:
        NoActiveUserError: In hostmodus zonder ingelogde gebruiker.
    """
    from gui.auth import current_user

    return REGISTRY.for_user(current_user())


def user_settings() -> MutableMapping:
    """Blijvende instellingen van de huidige gebruiker.

    Lokaal is dat ``app.storage.general`` (zoals altijd); in hostmodus een
    eigen instellingenbestand per gebruiker, zodat bijvoorbeeld de keuze over
    foutmeldingen en de laatst gebruikte runinstellingen persoonlijk zijn.

    Raises:
        NoActiveUserError: In hostmodus zonder ingelogde gebruiker.
    """
    from gui import hosting
    from gui.auth import current_user

    if not hosting.is_hosted():
        from nicegui import app

        return app.storage.general
    username = current_user()
    if username is None:
        raise NoActiveUserError("Geen ingelogde gebruiker bij deze actie.")
    return hosting.settings_for(username)


class _StateProxy:
    """Verwijst door naar :func:`current_state`; zo blijft ``STATE.x`` werken."""

    def __getattr__(self, name: str):
        return getattr(current_state(), name)

    def __setattr__(self, name: str, value) -> None:
        state = current_state()
        setattr(state, name, value)
        if name in _PERSISTED and state.root is not None:
            settings = user_settings()
            saved = dict(settings.get(_SETTINGS_KEY) or {})
            if saved.get(name) != value:  # alleen schrijven bij een wijziging
                saved[name] = value
                settings[_SETTINGS_KEY] = saved


#: De state van de huidige gebruiker. Lokaal één state voor de hele app; in
#: hostmodus per ingelogde gebruiker (zie :func:`current_state`).
STATE: AppState = _StateProxy()  # type: ignore[assignment]
