"""ProcessPanel: draai een CLI-commando en stream de uitvoer live naar de UI.

Gedeeld door de init-wizard (#266), de pipeline-runner (#268) en de benchmark-tab
(#270). Toont een statusbadge, een live-log en een stop-knop, en vertaalt fouten
via :func:`gui.errors.humanize_error`.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from collections.abc import Callable

from nicegui import ui

from gui import active_run, hosting, theme
from gui.errors import humanize_error
from gui.process import locate_cli
from gui.run_queue import UserBusyError, get_queue
from studentprognose.error_reporting import COMPONENT_ENV

#: Zo lang (seconden) krijgt een run om zelf te stoppen voordat hij wordt afgebroken.
_KILL_GRACE_S = 10

#: Status → (label, kleur, icoon).
_STATUS = {
    "idle": ("Nog niet gestart", theme.SUBTLE, "radio_button_unchecked"),
    "waiting": ("In de wachtrij…", theme.INK, "schedule"),
    "running": ("Bezig…", theme.INFO, "hourglass_top"),
    "success": ("Geslaagd", theme.POSITIVE, "task_alt"),
    "failed": ("Mislukt", theme.NEGATIVE, "error"),
    "stopped": ("Gestopt", theme.INK, "stop_circle"),
}


class ProcessPanel:
    """UI-paneel dat één subprocess tegelijk draait en de uitvoer streamt.

    Example:
        panel = ProcessPanel()
        await panel.run(["init"], cwd=project_dir, on_success=go_next)
    """

    def __init__(self, *, show_log: bool = True, show_status: bool = True) -> None:
        """Maak een procespaneel.

        Args:
            show_log: Toon de live-log (ingeklapt; opent bij een fout). Zet uit als de
                aanroeper zelf al voortgang/feedback toont (bv. de wizard).
            show_status: Toon de statusbadge ('Nog niet gestart', 'Bezig…', …)
                met stop-knop.
        """
        self._show_log = show_log
        self._show_status = show_status
        self._process: asyncio.subprocess.Process | None = None
        self._stopped = False
        self._timed_out = False
        # Gezet tijdens het wachten in de rij (hostmodus): stop() breekt dan
        # het wachten af in plaats van een proces te beëindigen.
        self._cancel_wait: asyncio.Event | None = None
        self._error_slot: ui.element
        self._log: ui.log | None = None
        self._log_box: ui.expansion | None = None
        self._all_lines: list[str] = []
        self._run: active_run.ActiveRun | None = None
        self._build()

    def output_text(self) -> str:
        """De volledige verzamelde uitvoer van de laatste run (voor parsing)."""
        return "\n".join(self._all_lines)

    def _build(self) -> None:
        with ui.column().classes("w-full gap-2"):
            if self._show_status:
                with ui.row().classes("w-full items-center justify-between"):
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        self._icon = ui.icon("radio_button_unchecked")
                        self._label = ui.label("Nog niet gestart").classes("text-sm")
                    self._stop_btn = ui.button(
                        "Stop", icon="stop", on_click=self.stop
                    ).props("flat color=dark")
                    self._stop_btn.set_visibility(False)
            if self._show_log:
                # Ingeklapt en pas zichtbaar tijdens een run: de voortgang staat
                # al in beeld. Bij een fout gaat de log vanzelf open.
                self._log_box = ui.expansion("Technische log", icon="terminal").classes(
                    "w-full"
                )
                self._log_box.set_visibility(False)
                with self._log_box:
                    self._log = ui.log(max_lines=2000).classes(
                        "w-full h-64 bg-white rounded-xl p-3 text-xs"
                    ).style(f"color: {theme.INK}; border: 1px solid {theme.LINE}")
            self._error_slot = ui.column().classes("w-full")

    def _set_status(self, state: str) -> None:
        if self._run is not None:
            if state in ("waiting", "running"):
                self._run.state = state
            else:
                self._run.finish(state)
        if not self._show_status:
            return
        label, color, icon = _STATUS[state]
        self._label.set_text(label)
        self._icon.props(f"name={icon}")
        self._icon.style(f"color: {color}")
        self._stop_btn.set_visibility(state in ("running", "waiting"))

    @property
    def stopped(self) -> bool:
        """True als de laatste run door de gebruiker is gestopt."""
        return self._stopped

    def stop(self) -> None:
        """Beëindig het lopende subprocess, of stop het wachten in de rij."""
        if self._cancel_wait is not None and not self._cancel_wait.is_set():
            self._stopped = True
            self._cancel_wait.set()
            return
        if self._process is not None and self._process.returncode is None:
            self._stopped = True
            self._terminate()
            self._push("— gestopt door gebruiker —")

    def _push(self, line: str) -> None:
        """Zet een regel in de log, als de pagina met die log nog bestaat."""
        if self._log is not None and not self._log.is_deleted:
            with contextlib.suppress(RuntimeError):
                self._log.push(line)

    def follow(self, run: active_run.ActiveRun) -> None:
        """Toon een run die op een andere pagina is gestart, en volg hem live.

        Args:
            run: De lopende run; de uitvoer tot nu toe verschijnt meteen.
        """
        self._error_slot.clear()
        if self._log is not None:
            self._log_box.set_visibility(True)
        done = {"n": 0}

        def _tick() -> None:
            for line in run.lines[done["n"] :]:
                self._push(line)
            done["n"] = len(run.lines)
            self._set_status(run.state)
            if self._show_status and run.state == "waiting":
                self._label.set_text(run.phase_label)
            if not run.busy:
                timer.cancel()
                self._all_lines = list(run.lines)
                if run.state == "success":
                    self._render_overridden_problems()
                elif run.state == "failed":
                    self._render_error("\n".join(run.lines[-40:]))

        if self._show_status:
            self._stop_btn.on("click", run.stop)
        timer = ui.timer(0.5, _tick)

    def _terminate(self) -> None:
        """Vraag het proces te stoppen; breek het af als dat niet snel gebeurt."""
        process = self._process
        if process is None:
            return
        _signal_process(process, force=False)
        if hosting.is_hosted():
            # Een vastgelopen run mag zijn plek in de wachtrij niet bezet houden.
            asyncio.get_running_loop().call_later(
                _KILL_GRACE_S, _signal_process, process, True
            )

    def _on_timeout(self) -> None:
        """De run duurt langer dan de tijdslimiet (hostmodus).

        Ook als het hoofdproces al klaar is maar een werker de uitvoer nog
        openhoudt: dan is de run voor de wachtrij nog niet afgelopen.
        """
        self._timed_out = True
        self._terminate()

    async def run(
        self,
        args: list[str],
        *,
        cwd: str,
        on_success: Callable[[], None] | None = None,
        on_line: Callable[[str], None] | None = None,
        on_queue: Callable[[int], None] | None = None,
    ) -> int:
        """Draai ``studentprognose <args>`` in ``cwd`` en stream de uitvoer.

        In hostmodus (#350) gaat een run (alles behalve ``init``) eerst door de
        wachtrij, en controleert het paneel dat de run alleen bestanden in het
        eigen project gebruikt.

        Args:
            args: Argumenten ná ``studentprognose``.
            cwd: Werkmap voor het subprocess.
            on_success: Callback bij exitcode 0.
            on_line: Callback per uitvoerregel.
            on_queue: Callback met de plek in de wachtrij (alleen hostmodus,
                alleen als de run moet wachten).

        Returns:
            De exitcode van het proces (of ``-1`` bij een startfout, een
            geweigerde run of afgebroken wachten).
        """
        self._error_slot.clear()
        self._run = None
        is_init = bool(args) and args[0] == "init"
        if not is_init and active_run.busy(active_run.owner_key()) is not None:
            self._set_status("failed")
            self._render_error_banner(
                "Er draait al een voorspelling of benchmark van je.",
                "Wacht tot die klaar is of stop hem eerst, met de balk bovenaan de pagina.",
            )
            return -1
        if self._log is not None:
            self._log.clear()
            self._log_box.set_visibility(True)
            self._log_box.close()
        self._all_lines = []
        self._stopped = False
        self._timed_out = False
        self._set_status("running")

        try:
            exe = locate_cli()
        except FileNotFoundError as exc:
            self._set_status("failed")
            self._render_error(str(exc))
            return -1

        owner: str | None = None
        if hosting.is_hosted():
            refusal = _hosted_refusal(cwd)
            if refusal is not None:
                self._set_status("failed")
                self._render_error_banner(*refusal)
                return -1
            # Alleen echte runs gaan door de wachtrij; ``init`` is licht.
            if not is_init:
                from gui.auth import current_user

                owner = current_user()
                if owner is None:
                    self._set_status("failed")
                    self._render_error_banner(
                        "Je bent niet meer ingelogd.",
                        "Herlaad de pagina en log opnieuw in.",
                    )
                    return -1
        if not is_init:
            self._register(args, cwd)
        if owner is not None and not await self._wait_for_turn(owner, on_queue):
            return -1

        try:
            if owner is not None:
                # Opnieuw controleren: tijdens het wachten in de rij kan de
                # configuratie zijn aangepast.
                refusal = _hosted_refusal(cwd)
                if refusal is not None:
                    self._set_status("failed")
                    self._render_error_banner(*refusal)
                    return -1
            # Een project zonder eigen keuze krijgt de GUI-keuze voor
            # foutmeldingen (#336), ook als er sinds het aanmaken geen pagina
            # opnieuw laadde (bijv. de demo: init en run in één keer). Binnen
            # de try, zodat een plek in de wachtrij altijd wordt vrijgegeven.
            from gui.components.consent import gui_choice, sync_project_consent
            from gui.state import user_settings

            sync_project_consent(
                os.path.join(cwd, "configuration", "configuration.json"),
                gui_choice(user_settings()),
            )
            return await self._run_process(exe, args, cwd, on_success, on_line)
        finally:
            if self._run is not None and self._run.busy:
                self._run.finish("failed")  # onverwacht afgebroken
            if owner is not None:
                get_queue().release(owner)

    def _register(self, args: list[str], cwd: str) -> None:
        """Maak deze run bekend, zodat elke pagina hem kan tonen en stoppen."""
        self._run = active_run.register(
            active_run.ActiveRun(
                owner=active_run.owner_key(),
                project_dir=cwd,
                stop=self.stop,
                is_prediction=not args or args[0].startswith("-"),
            )
        )
        with contextlib.suppress(RuntimeError):  # geen pagina-context (bijv. in tests)
            self._run.shown_in.add(ui.context.client.id)

    async def _wait_for_turn(
        self, owner: str, on_queue: Callable[[int], None] | None
    ) -> bool:
        """Wacht in de rij tot de run mag starten (hostmodus).

        Returns:
            True als de run mag starten; False als de gebruiker al een run
            heeft of het wachten heeft gestopt.
        """
        queue = get_queue()

        def _position(n: int) -> None:
            if self._run is not None:
                self._run.position = n
            if self._show_status:
                self._label.set_text(f"In de wachtrij, plek {n}")
            self._push(f"In de wachtrij: plek {n}. De run start vanzelf zodra er plek is.")
            if on_queue is not None:
                on_queue(n)

        self._cancel_wait = cancel = asyncio.Event()
        # Heeft de gebruiker geen enkele pagina meer open, dan verlaat de run de rij:
        # anders draait hij later zonder dat iemand de uitkomst ziet, en wachten
        # anderen daar onnodig op. Naar een andere pagina gaan mag wel.
        watcher = asyncio.create_task(_cancel_when_absent(self._run, cancel))
        try:
            full = queue.max_concurrent is not None and (
                queue.waiting_count > 0 or queue.running_count >= queue.max_concurrent
            )
            if full and not queue.is_busy(owner):
                self._set_status("waiting")
            acquired = await queue.acquire(
                owner, on_position=_position, cancel=self._cancel_wait
            )
        except UserBusyError as exc:
            self._set_status("failed")
            self._render_error_banner(str(exc), None)
            return False
        finally:
            self._cancel_wait = None
            watcher.cancel()
        if not acquired:
            from gui.components.states import info_banner

            self._set_status("stopped")
            with contextlib.suppress(RuntimeError), self._error_slot:
                info_banner("Je hebt het wachten gestopt. Er is geen run gestart.")
            return False
        self._set_status("running")
        return True

    async def _run_process(
        self,
        exe: str,
        args: list[str],
        cwd: str,
        on_success: Callable[[], None] | None,
        on_line: Callable[[str], None] | None,
    ) -> int:
        """Start het subprocess en stream de uitvoer (zie :meth:`run`)."""
        try:
            self._process = await asyncio.create_subprocess_exec(
                exe,
                *args,
                cwd=cwd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                # Een eventuele foutmelding (alleen met toestemming, #336)
                # krijgt zo het onderdeel "gui" i.p.v. "cli".
                # In hostmodus zonder de hostinstellingen (geheimen) en met
                # een begrensd aantal rekenkernen per run (#350).
                # PYTHONUNBUFFERED: anders komt de uitvoer pas aan het eind
                # binnen en staat de voortgang al die tijd stil.
                env={
                    **hosting.subprocess_env(),
                    COMPONENT_ENV: "gui",
                    "PYTHONUNBUFFERED": "1",
                },
                # Eigen procesgroep, zodat stoppen ook de parallelle werkers
                # van de pipeline beëindigt (genegeerd op Windows).
                start_new_session=hosting.is_hosted(),
            )
        except OSError as exc:
            self._set_status("failed")
            self._render_error(str(exc))
            return -1

        minutes = hosting.get_config().run_timeout_minutes
        timer = (
            asyncio.get_running_loop().call_later(minutes * 60, self._on_timeout)
            if minutes is not None
            else None
        )
        try:
            tail = await self._stream_output(self._process, on_line)
            returncode = await self._process.wait()
        finally:
            if timer is not None:
                timer.cancel()
            if hosting.is_hosted() and self._process.returncode is None:
                # Afgebroken door een fout: de plek in de rij komt zo vrij, dus
                # het proces mag niet onzichtbaar doorrekenen.
                self._terminate()

        if returncode == 0:
            self._set_status("success")
            self._render_overridden_problems()
            if on_success is not None:
                on_success()
        elif self._timed_out:
            self._set_status("failed")
            self._render_error_banner(
                f"De run duurde langer dan {minutes} minuten en is gestopt.",
                "Probeer het met minder jaren, weken of opleidingen. De "
                "resultaten van je vorige geslaagde run zijn ongewijzigd.",
            )
        elif self._stopped:
            # Bewust gestopt is geen fout: zeg dat ook zo, en dat er niets
            # verloren is gegaan (#322).
            from gui.components.states import info_banner

            self._set_status("stopped")
            with contextlib.suppress(RuntimeError), self._error_slot:
                info_banner(
                    "Run gestopt. Er is geen nieuwe prognose gemaakt; de "
                    "resultaten van je vorige geslaagde run zijn ongewijzigd."
                )
        else:
            self._set_status("failed")
            self._render_error("\n".join(tail))
        return returncode

    async def _stream_output(
        self,
        process: asyncio.subprocess.Process,
        on_line: Callable[[str], None] | None,
    ) -> list[str]:
        """Toon de uitvoer van het proces en geef de laatste regels terug."""
        assert process.stdout is not None
        tail: list[str] = []
        async for raw in process.stdout:
            line = raw.decode("utf-8", errors="replace").rstrip("\n")
            self._push(line)
            if self._run is not None:
                self._run.add_line(line)
            self._all_lines.append(line)
            tail.append(line)
            if on_line is not None:
                with contextlib.suppress(RuntimeError):  # pagina intussen verlaten
                    on_line(line)
            if len(tail) > 40:
                tail.pop(0)
        return tail

    def _render_overridden_problems(self) -> None:
        """Toon validatieproblemen die door ``--yes`` niet tot een stop leidden.

        Zonder deze banner eindigt een run met bijvoorbeeld een extreme
        afwijking ten opzichte van vorig jaar als gewoon "Geslaagd" (#322).
        """
        from gui.components.states import warning_banner
        from gui.process import overridden_problems

        problems = overridden_problems(self._all_lines)
        if not problems:
            return
        with contextlib.suppress(RuntimeError), self._error_slot:
            warning_banner(
                "De run is geslaagd, maar de validatie vond problemen die de "
                "prognose onbetrouwbaar kunnen maken. Vanaf de opdrachtregel "
                "zou de run hier stoppen of om bevestiging vragen. Controleer "
                "je data voordat je deze resultaten gebruikt.",
                problems[:10]
                + ([f"… en nog {len(problems) - 10} meldingen (zie de log)"] if len(problems) > 10 else []),
            )

    def _render_error(self, raw: str) -> None:
        """Toon een actiegerichte foutmelding onder de log."""
        if self._log_box is not None:
            self._log_box.open()
        friendly = humanize_error(raw)
        self._render_error_banner(friendly.message, friendly.hint)

    def _render_error_banner(self, message: str, hint: str | None) -> None:
        from gui.components.states import error_banner

        with contextlib.suppress(RuntimeError), self._error_slot:
            error_banner(message, hint)


async def _cancel_when_absent(run: active_run.ActiveRun | None, cancel: asyncio.Event) -> None:
    """Breek het wachten af zodra de gebruiker geen pagina meer open heeft."""
    while run is not None and not run.absent:
        await asyncio.sleep(5)
    if run is not None:
        cancel.set()


def _signal_process(process: asyncio.subprocess.Process, force: bool) -> None:
    """Stop een run (hostmodus op POSIX: de hele procesgroep).

    De groep kan nog werkers bevatten als het hoofdproces al klaar is; die
    houden de uitvoer open. Daarom telt hier de groep, niet het hoofdproces.
    """
    try:
        if hosting.is_hosted() and os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
        elif process.returncode is None:
            process.kill() if force else process.terminate()
    except ProcessLookupError:
        pass  # al gestopt


def _hosted_refusal(cwd: str) -> tuple[str, str | None] | None:
    """Reden om een run in hostmodus te weigeren, of ``None`` als hij mag.

    Een run mag alleen in een project binnen de eigen opslagplek draaien, en
    alleen met paden in de configuratie die binnen dat project blijven.
    """
    from gui import config_io
    from gui.state import NoActiveUserError, current_state

    try:
        root = current_state().root
    except NoActiveUserError:
        return ("Je bent niet meer ingelogd.", "Herlaad de pagina en log opnieuw in.")
    if root is None or not hosting.is_within(cwd, root):
        return ("Deze projectmap ligt buiten je eigen opslagplek.", None)
    config_path = os.path.join(cwd, "configuration", "configuration.json")
    try:
        config = config_io.load_config(config_path) if os.path.isfile(config_path) else {}
    except (OSError, ValueError):
        config = {}
    outside = hosting.config_paths_outside(config, cwd)
    if outside:
        return (
            "De configuratie verwijst naar bestanden buiten je project. In de "
            "gehoste versie mag een run alleen bestanden in je eigen project "
            "gebruiken. Pas deze paden aan op de pagina Configuratie: "
            + "; ".join(outside),
            "Gebruik paden relatief aan je project, zoals data/input/....",
        )
    return None
