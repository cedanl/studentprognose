"""ProgressCard: geanimeerde fase-voortgangsbalk voor de pipeline-runner.

Detecteert bekende log-markers van ``studentprognose`` en beweegt een
voortgangsbalk van fase naar fase. Gebruikt ``ui.timer`` voor vloeiende
animatie en een verstreken/geschatte tijdweergave.
"""

from __future__ import annotations

import time

from nicegui import ui

from gui import theme
from gui.active_run import PHASES, ActiveRun, moment_of, phase_of

_CREEP_PER_TICK = 0.0007  # kruipsnelheid per 200ms-tick (~0.35%/s)
_EASE_RUNNING = 0.22  # ease-factor tijdens run
_EASE_DONE = 0.55  # snellere ease-factor bij afronden
_TICK_MS = 200


def _fmt(seconds: float) -> str:
    s = int(seconds)
    m, s = divmod(s, 60)
    return f"{m}:{s:02d}"



class ProgressCard:
    """Fase-voortgangsbalk die log-regels van de pipeline verwerkt.

    Example::
        card = ProgressCard()
        card.start()
        await panel.run(args, cwd=..., on_line=card.on_line)
        card.complete(success=True)
    """

    def __init__(self) -> None:
        self._phase_idx: int = -1
        self._target: float = 0.0
        self._display: float = 0.0
        self._start_time: float | None = None
        self._done: bool = False
        self._success: bool | None = None
        self._stopped: bool = False
        self._end_time: float | None = None
        self._timer: ui.timer | None = None
        self._build()
        # Timer created here (in build context) and kept inactive until start().
        # Creating it in start() fails when the triggering element's context slot
        # has been deleted by container.clear() just before start() is called.
        self._timer = ui.timer(_TICK_MS / 1000, self._tick, active=False)

    # ------------------------------------------------------------------
    # Publieke API
    # ------------------------------------------------------------------

    def follow(self, run: ActiveRun) -> None:
        """Toon een run die al loopt: haal de gemiste regels in en volg hem live."""
        self.start(started=run.started)
        seen = {"n": 0}

        def _catch_up() -> None:
            for line in run.lines[seen["n"] :]:
                self.on_line(line)
            seen["n"] = len(run.lines)
            if run.state == "waiting":
                self._phase_lbl.set_text(run.phase_label)
            if not run.busy:
                timer.cancel()
                self._end_time = run.ended
                self.complete(success=run.state == "success", stopped=run.state == "stopped")

        timer = ui.timer(0.5, _catch_up)

    def start(self, *, started: float | None = None) -> None:
        """Reset de kaart, maak hem zichtbaar en start de timer.

        Args:
            started: Starttijd van een run die al loopt; standaard nu.
        """
        self._phase_idx = -1
        self._target = 0.0
        self._display = 0.0
        self._done = False
        self._success = None
        self._stopped = False
        self._end_time = None
        self._start_time = started or time.time()

        self._card.set_visibility(True)
        self._phase_lbl.set_text("Starten…")
        self._step_lbl.set_text("")
        self._timer_lbl.set_text("")
        self._moments.clear()
        self._apply_bar(0.0)
        self._render_stepper()

        if self._timer is not None:
            self._timer.interval = _TICK_MS / 1000
            self._timer.active = True

    def on_line(self, line: str) -> None:
        """Verwerk één logregel en spring naar de bijbehorende fase."""
        moment = moment_of(line)
        if moment:
            self._add_moment(*moment)
        phase = phase_of(line)
        if phase is not None and phase > self._phase_idx:
            self._phase_idx = phase
            self._target = PHASES[phase][1]
            self._phase_lbl.set_text(f"{PHASES[phase][0]}…")
            self._step_lbl.set_text(f"Stap {phase + 1} van {len(PHASES)}")
            self._render_stepper()

    def _add_moment(self, year: int, week: int) -> None:
        """Laat zien welke week nu wordt voorspeld; de vorige zijn dan klaar."""
        with self._moments:
            ui.label(f"{year} · week {week}").classes("sp-pill blue")

    def complete(self, *, success: bool, stopped: bool = False) -> None:
        """Markeer de run als afgerond.

        Args:
            success: True bij exitcode 0.
            stopped: True als de gebruiker de run zelf heeft gestopt; dat
                tonen we als "Gestopt" in plaats van als fout.
        """
        self._done = True
        self._success = success
        self._stopped = stopped
        self._step_lbl.set_text("")
        # Eindtijd meteen tonen: anders staat er tijdens de afrondingsanimatie
        # nog "~0:09 resterend" naast "Klaar" (#322).
        self._set_final_time()
        if success:
            self._target = 1.0  # succesvolle run: vul de balk helemaal
            self._phase_lbl.set_text("Klaar")
        elif stopped:
            self._phase_lbl.set_text("Gestopt")
        else:
            # Mislukt: stop op huidige positie — eerlijk beeld van hoever het kwám
            self._phase_lbl.set_text("Mislukt")
        self._render_stepper()

    # ------------------------------------------------------------------
    # Interne opbouw
    # ------------------------------------------------------------------

    def _build(self) -> None:
        with ui.card().classes("w-full") as self._card:
            self._card.set_visibility(False)

            # Stepper (HTML, volledig vervangen bij fase-overgang)
            self._stepper_el = ui.html("").classes("w-full")

            # Voortgangsbalk — iets hoger voor meer gewicht
            with ui.element("div").style(
                f"width:100%; height:10px; background:{theme.SURFACE}; "
                "border-radius:9999px; overflow:hidden; margin:2px 0 6px"
            ):
                self._bar_el = ui.element("div").style(
                    f"height:100%; width:0%; border-radius:9999px; "
                    f"background:{theme.PRIMARY}; "
                    "transition:width 0.35s ease-out"
                )

            # Welke weken al aan de beurt zijn geweest
            self._moments = ui.row().classes("gap-1.5 w-full")

            # Onderschrift: fase + stapnummer links, timer rechts
            with ui.row().classes("w-full items-center justify-between gap-2"):
                with ui.row().classes("items-center gap-2 no-wrap"):
                    self._phase_lbl = (
                        ui.label("")
                        .classes("text-sm font-semibold")
                        .props('role=status aria-live=polite')
                    )
                    self._step_lbl = (
                        ui.label("").classes("text-xs").style(f"color:{theme.MUTED}")
                    )
                self._timer_lbl = (
                    ui.label("")
                    .classes("text-xs text-right")
                    .style(f"color:{theme.MUTED}")
                )

    # ------------------------------------------------------------------
    # Animatie
    # ------------------------------------------------------------------

    def _apply_bar(self, value: float) -> None:
        pct = value * 100
        color = (
            theme.PRIMARY
            if self._success is None or self._stopped
            else theme.POSITIVE if self._success else theme.NEGATIVE
        )
        self._bar_el.style(
            f"height:100%; width:{pct:.1f}%; border-radius:9999px; "
            f"background:{color}; transition:width 0.35s ease-out"
        )

    def _tick(self) -> None:  # noqa: C901
        try:
            self._tick_inner()
        except RuntimeError:
            # Element deleted (browser tab closed mid-run).
            if self._timer:
                self._timer.active = False

    def _set_final_time(self) -> None:
        """Toon de totale duur met een label dat bij de uitkomst past."""
        if not self._start_time:
            return
        if self._success:
            label = "Klaar in"
        elif self._stopped:
            label = "Gestopt na"
        else:
            label = "Mislukt na"
        if self._end_time is None:
            self._end_time = time.time()
        self._timer_lbl.set_text(f"{label} {_fmt(self._end_time - self._start_time)}")

    def _tick_inner(self) -> None:
        ease = _EASE_DONE if self._done else _EASE_RUNNING

        # Stop zodra done + op eindpositie geconvergeerd
        converged = (
            self._display >= 0.997                        # succes → 100%
            if self._success
            else abs(self._display - self._target) < 0.002  # fout → huidige positie
        )
        if self._done and converged:
            if self._timer:
                self._timer.active = False
            self._apply_bar(1.0 if self._success else self._display)
            self._set_final_time()
            return

        # Langzaam kruipen binnen de huidige fase
        if not self._done and self._phase_idx >= 0:
            next_i = self._phase_idx + 1
            ceiling = (
                PHASES[next_i][1] - 0.04
                if next_i < len(PHASES)
                else PHASES[self._phase_idx][1]
            )
            if self._target < ceiling:
                self._target = min(self._target + _CREEP_PER_TICK, ceiling)

        # Vloeiend bewegen richting doel
        gap = self._target - self._display
        self._display = max(0.0, min(1.0, self._display + gap * ease))
        self._apply_bar(self._display)

        # Tijdlabel
        if self._start_time is not None:
            elapsed = time.time() - self._start_time
            if not self._done:
                if self._display > 0.10 and elapsed > 6:
                    remaining = (elapsed / self._display) * (1.0 - self._display)
                    self._timer_lbl.set_text(
                        f"{_fmt(elapsed)} verstreken · ~{_fmt(remaining)} resterend"
                    )
                else:
                    self._timer_lbl.set_text(f"{_fmt(elapsed)} verstreken")

    # ------------------------------------------------------------------
    # Stepper HTML
    # ------------------------------------------------------------------

    def _render_stepper(self) -> None:
        self._stepper_el.set_content(self._build_stepper_html())

    def _build_stepper_html(self) -> str:
        parts: list[str] = []
        previous_done = False
        for i, (label, _progress, _marker) in enumerate(PHASES):
            is_done = i < self._phase_idx or (self._done and i <= self._phase_idx)
            is_active = i == self._phase_idx and not self._done
            state = "is-done" if is_done else "is-active" if is_active else ""
            if i:
                parts.append(f'<div class="sp-step-line {"is-done" if previous_done else ""}"></div>')
            parts.append(
                f'<div class="sp-step {state}"><div class="sp-step-dot">'
                f"{'✓' if is_done else i + 1}</div><span>{label}</span></div>"
            )
            previous_done = is_done
        return f'<div class="sp-steps">{"".join(parts)}</div>'
