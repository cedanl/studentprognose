"""Gedeelde paginaschil: header en zijbalknavigatie.

Implementeert het navigatiemodel uit :mod:`gui.nav`:

De zijbalk is tegelijk navigatie en voortgang: de vier stappen staan op volgorde,
met een vinkje op afgeronde stappen. Nog-niet-toegankelijke bestemmingen staan
uitgeschakeld, zodat de gebruiker de volledige flow ziet zonder vast te lopen. Op
een smal scherm klapt de zijbalk in achter de menuknop.

Zie ``gui/DESIGN.md`` voor de stijlgids.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager

from nicegui import ui

from gui import active_run, feedback, hosting, nav, run_history, theme
from gui.components import style
from gui.process import overridden_problems
from gui.state import STATE


def _navigate(route: str) -> None:
    ui.navigate.to(route)


def _requires_project(route: str) -> bool:
    """True als de route pas zin heeft nadat er een project is gekozen."""
    return route not in ("/", "/wizard", "/methodologie")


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


def _drawer(active: str) -> ui.left_drawer:
    """Render de zijbalk met project, stappen en de schakelaar voor foutmeldingen."""
    # value=False + show-if-above: Quasar opent de zijbalk zelf op een breed
    # scherm. Zo is er geen JS-roundtrip nodig (die timet soms) en bedekt hij op
    # een telefoon niet de hele pagina.
    with (
        ui.left_drawer(value=False)
        .props("show-if-above breakpoint=1023 width=256")
        .classes("gap-1 p-4")
        .style(
            f"background:#fff; border-right:1px solid {theme.LINE};"
            "display:flex; flex-direction:column; flex-wrap:nowrap;"
        )
    ) as drawer:
        if STATE.is_initialised:
            _project_block()
        for item in nav.all_items():
            _nav_item(item, active)

        # ── Foutmeldingen delen — gepind onderaan de zijbalk ────────────────
        ui.element("div").style("flex: 1;")  # duwt de schakelaar naar beneden
        from gui.components.consent import consent_toggle

        with ui.element("div").classes("w-full pt-2 pb-3"):
            consent_toggle(active)
    return drawer


def _project_block() -> None:
    """Toon welk project actief is, zodat duidelijk is waarin de pipeline draait."""
    name = os.path.basename(STATE.project_dir or "")
    # Gehost (#350): geen serverpaden tonen, alleen de projectnaam.
    path = "" if hosting.is_hosted() else (STATE.project_dir or "")
    with ui.row().classes("w-full items-center gap-3 no-wrap p-3 mb-2").style(
        f"background:{theme.TINT_YELLOW}; border-radius:14px;"
    ) as block:
        ui.icon("science" if STATE.is_demo else "folder_open").classes("text-xl").style(
            f"color:{theme.PRIMARY}"
        )
        with ui.column().classes("gap-0 min-w-0"):
            ui.label("Demoproject" if STATE.is_demo else "Project").classes(
                "text-xs"
            ).style(f"color:{theme.MUTED}")
            ui.label("Voorbeelddata" if STATE.is_demo else name).classes(
                "text-sm font-semibold w-full truncate"
            )
    block.tooltip(path or name)


def _nav_item(item: nav.NavItem, active: str) -> None:
    """Eén bestemming: actief, afgerond (vinkje), nog te doen of uitgeschakeld."""
    built = nav.is_available(item.route)
    enabled = built and (
        STATE.is_initialised
        or not _requires_project(item.route)
        # Eerdere uitkomsten blijven te bekijken als er geen project open is.
        or (item.route == "/output" and bool(run_history.find_historical_runs(root=STATE.root)))
    )
    is_active = item.route == active
    done = item.step is not None and _step_completed(item.route)
    # Een uitgeschakelde q-btn vangt geen hover-events, dus de tooltip hangt aan
    # een wrapper zodat de uitleg tóch verschijnt.
    with ui.element("div").classes("sp-nav" + (" is-active" if is_active else "")) as wrapper:
        btn = ui.button(
            item.label,
            icon=item.icon,
            on_click=(lambda r=item.route: _navigate(r)) if enabled else None,
        ).props("flat align=left color=grey-9")
        if is_active:
            btn.props("aria-current=page")
        if done:
            btn.props("icon-right=check_circle")
        if not enabled:
            btn.props("disable")
            wrapper.tooltip(
                "Zet eerst een project op (stap 1)" if built else "Nog in ontwikkeling"
            )


def _feedback_button(active: str) -> None:
    """Ronde knop rechtsonder op elke pagina die de vragenlijst opent."""
    with ui.page_sticky(position="bottom-right", x_offset=20, y_offset=20):
        ui.button(icon="chat", on_click=lambda: _open_feedback(active)).props(
            'round unelevated color=accent aria-label="Feedback geven"'
        ).tooltip("Feedback geven")


def _open_feedback(active: str) -> None:
    """Korte vragenlijst: twee vragen met knoppen en één open vraag."""
    data_dir = hosting.get_config().data_dir if hosting.is_hosted() else None
    answers: dict[str, str | None] = {}

    with ui.dialog() as dialog, ui.card().classes("w-[30rem] max-w-full gap-4"):
        with ui.row().classes("w-full items-center justify-between no-wrap"):
            ui.label("Wat vind je ervan?").classes("text-lg font-semibold")
            ui.button(icon="close", on_click=dialog.close).props(
                'flat round dense color=grey-8 aria-label="Sluiten"'
            )
        for key, (question, options) in feedback.QUESTIONS.items():
            with ui.column().classes("w-full gap-1"):
                ui.label(question).classes("text-sm font-medium")
                ui.toggle(
                    list(options),
                    clearable=True,
                    on_change=lambda e, key=key: answers.__setitem__(key, e.value),
                ).props(
                    f'unelevated spread no-caps toggle-color=primary color=grey-3 text-color=dark '
                    f'aria-label="{question}"'
                ).classes("w-full")
        text = (
            ui.textarea("Wat ging goed, en wat kan beter?")
            .props(f"outlined autogrow maxlength={feedback.MAX_TEXT}")
            .classes("w-full")
        )
        ui.label(
            "We bewaren je antwoorden zonder je naam. Zet er geen persoonsgegevens in."
            if data_dir
            else "Je mailprogramma opent met je antwoorden; je verstuurt de mail zelf naar "
            f"{feedback.FEEDBACK_ADDRESS}. Geen mailprogramma? Kopieer dan de tekst."
        ).classes("text-xs").style(f"color:{theme.MUTED}")

        def _filled() -> str | None:
            message = feedback.as_text(answers, text.value or "")
            if not message:
                ui.notify("Beantwoord eerst minstens één vraag.", type="warning")
            return message or None

        def _send() -> None:
            message = _filled()
            if message is None:
                return
            if data_dir is None:
                ui.navigate.to(feedback.feedback_mailto(message))
                dialog.close()
                return
            try:
                feedback.store(data_dir, answers, text.value or "", active)
            except OSError:
                ui.notify(
                    f"Opslaan lukte niet. Mail je feedback naar {feedback.FEEDBACK_ADDRESS}.",
                    type="negative",
                )
                return
            dialog.close()
            ui.notify("Dank je wel! Je feedback is opgeslagen.", type="positive")

        def _copy() -> None:
            message = _filled()
            if message is not None:
                ui.clipboard.write(message)
                ui.notify("Gekopieerd.", type="positive")

        with ui.row().classes("w-full justify-end gap-2"):
            if data_dir is None:
                ui.button("Kopieer tekst", icon="content_copy", on_click=_copy).props("flat")
            ui.button(
                "Versturen" if data_dir else "Open in mail", icon="send", on_click=_send
            ).props("unelevated")
    dialog.on("hide", dialog.delete)
    dialog.open()


def _account_menu() -> None:
    """Gehost (#350): wie is ingelogd, eigen data verwijderen en uitloggen."""
    from gui.auth import current_user, is_anonymous

    username = current_user() or ""
    anonymous = is_anonymous(username)
    tooltip = "Werkruimte in deze browser" if anonymous else username
    with ui.button(icon="account_circle").props(
        'flat dense round color=grey-9 aria-label="Je werkruimte"'
    ).tooltip(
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
                    ).classes("text-xs").style(f"color:{theme.MUTED}")
                else:
                    ui.label("Ingelogd als").classes("text-xs").style(f"color:{theme.MUTED}")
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


def confirm_close_project(target: str = "/") -> None:
    """Vraag bevestiging en sluit daarna het project. De bestanden blijven bestaan.

    Args:
        target: Pagina waar je na het sluiten uitkomt.
    """
    name = "de demo" if STATE.is_demo else os.path.basename(STATE.project_dir or "")

    def _close() -> None:
        STATE.project_dir = None
        STATE.config_saved = False
        ui.navigate.to(target)

    if hosting.is_hosted():
        after = (
            "Heb je al een voorspelling gemaakt, dan vind je die terug bij Resultaten. "
            "Projecten worden na "
            f"{hosting.get_config().retention_days} dagen zonder gebruik verwijderd."
        )
    else:
        after = f"De bestanden blijven staan in {STATE.project_dir}."
    with ui.dialog() as dialog, ui.card().classes("w-[30rem] max-w-full"):
        ui.label("Project sluiten?").classes("text-lg font-semibold")
        ui.label(f"Je sluit {name}. {after}").classes("text-sm break-words")
        if active_run.busy(active_run.owner_key()) is not None:
            ui.label("Je lopende voorspelling gaat gewoon door.").classes("text-sm")
        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Annuleren", on_click=dialog.close).props("flat")
            ui.button("Project sluiten", icon="close", on_click=_close).props("unelevated")
    dialog.on("hide", dialog.delete)
    dialog.open()


def _header(title: str, drawer: ui.left_drawer) -> None:
    """Witte balk met menuknop (smal scherm), woordmerk, paginatitel en acties."""
    with (
        ui.header(elevated=False)
        .classes("items-center justify-between no-wrap px-4 py-2")
        .style(f"background:#fff; color:{theme.INK}; border-bottom:1px solid {theme.LINE};")
    ):
        with ui.row().classes("items-center gap-3 no-wrap"):
            ui.button(icon="menu", on_click=drawer.toggle).props(
                'flat round dense color=grey-9 aria-label="Menu"'
            ).classes("lt-md")
            with (
                ui.link(target="/")
                .classes("no-underline")
                .style(f"color:{theme.INK}")
                .props('aria-label="Studentprognose, naar de startpagina"')
            ):
                with ui.row().classes("items-center gap-2 no-wrap"):
                    ui.image("/gui-assets/logo.svg").classes("w-9 h-9").props('alt=""')
                    ui.html(
                        '<span style="font-size:18px;font-weight:700;letter-spacing:-.4px">'
                        f'Student<span style="color:{theme.HIGHLIGHT}">prognose</span></span>'
                    )
            ui.label(title).classes("text-sm gt-sm pl-3").style(
                f"color:{theme.MUTED}; border-left:1px solid {theme.LINE}"
            )
        with ui.row().classes("items-center gap-3 no-wrap"):
            ui.image("/gui-assets/npuls-logo.svg").classes("w-24 gt-xs").props(
                'alt="Npuls" fit=contain no-spinner'
            )
            ui.button(
                "Presenteren", icon="slideshow", on_click=lambda: ui.run_javascript("spPresent(true)")
            ).props("flat dense color=grey-9").classes("sp-present-btn gt-sm").tooltip(
                "Groot in beeld, zonder menu. Sluit af met Esc."
            )
            if STATE.is_initialised:
                ui.button(
                    "Project sluiten", icon="close", on_click=lambda: confirm_close_project()
                ).props('flat dense color=grey-9 aria-label="Project sluiten"').classes("sp-reset")
            if hosting.is_hosted():
                _account_menu()


#: Presenteren blijft aan als je naar een andere pagina gaat, tot je het uitzet.
_PRESENT_SCRIPT = """<script>
window.spPresent = on => {
  sessionStorage.setItem('sp-present', on ? '1' : '');
  document.body.classList.toggle('sp-present', on);
  if (on) document.documentElement.requestFullscreen?.().catch(() => {});
  else if (document.fullscreenElement) document.exitFullscreen();
  setTimeout(() => window.dispatchEvent(new Event('resize')), 60);
};
if (sessionStorage.getItem('sp-present')) document.body.classList.add('sp-present');
document.addEventListener('fullscreenchange', () => { if (!document.fullscreenElement) spPresent(false); });
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && document.body.classList.contains('sp-present')
      && !document.querySelector('.q-dialog__inner')) spPresent(false);
});
</script>"""


def _present_bar() -> None:
    """Kleine balk tijdens het presenteren: andere pagina kiezen of stoppen."""
    with ui.element("nav").classes("sp-present-bar").props('aria-label="Presentatie"'):
        for route, label in (
            ("/", "Start"),
            ("/output", "Resultaten"),
            ("/benchmark", "Benchmark"),
            ("/spel", "Versla het model"),
            ("/methodologie", "Zo werkt het"),
        ):
            if STATE.is_initialised or not _requires_project(route):
                ui.button(label, on_click=lambda r=route: _navigate(r)).props(
                    "flat dense color=dark"
                )
        ui.button(
            "Stoppen", icon="close", on_click=lambda: ui.run_javascript("spPresent(false)")
        ).props("unelevated dense")


#: Uitkomst van een run → icoon en tekst in de balk.
_RUN_RESULT = {
    "success": ("check_circle", "is klaar"),
    "failed": ("error", "is niet gelukt"),
    "stopped": ("stop_circle", "is gestopt"),
}


def _run_bar(active: str) -> None:
    """Balk met de lopende run, zodat je hem overal kunt volgen en stoppen.

    De pagina die de voortgang zelf al toont, laat de balk weg.

    Args:
        active: Route van de huidige pagina.
    """
    owner = active_run.owner_key()
    client_id = ui.context.client.id
    finished = active_run.get(owner)
    if finished is not None and not finished.busy and active in ("/output", "/run"):
        finished.dismissed = True  # de uitkomst staat op deze pagina

    with ui.row().classes("sp-runbar items-center no-wrap gap-3").props("role=status") as bar:
        spinner = ui.spinner(size="22px")
        icon = ui.icon("check_circle").classes("text-xl")
        with ui.column().classes("gap-0 grow min-w-0"):
            title = ui.label("").classes("text-sm font-semibold")
            detail = ui.label("").classes("text-xs").style(f"color:{theme.INK}")
        stop = ui.button("Stop", icon="stop").props("flat dense color=dark")
        look = ui.button("Bekijk voortgang").props("unelevated dense")
        close = ui.button(icon="close").props('flat round dense color=dark aria-label="Sluiten"')
    bar.set_visibility(False)

    def _run() -> active_run.ActiveRun | None:
        return active_run.get(owner)

    def _stop() -> None:
        if (run := _run()) is not None:
            run.stop()

    def _look() -> None:
        run = _run()
        if run is None or not run.is_prediction:
            ui.navigate.to("/benchmark")
        else:
            ui.navigate.to("/output" if run.state == "success" else "/run")

    def _close() -> None:
        if (run := _run()) is not None:
            run.dismissed = True
        bar.set_visibility(False)

    stop.on_click(_stop)
    look.on_click(_look)
    close.on_click(_close)

    def _tick() -> None:
        run = _run()
        if run is None:
            return
        run.last_seen = time.time()
        visible = not run.dismissed and client_id not in run.shown_in
        bar.set_visibility(visible)
        if not visible:
            return
        what = "Je voorspelling" if run.is_prediction else "Je benchmark"
        spinner.set_visibility(run.busy)
        icon.set_visibility(not run.busy)
        stop.set_visibility(run.busy)
        close.set_visibility(not run.busy)
        if run.busy:
            minutes, seconds = divmod(int(time.time() - run.started), 60)
            title.set_text(f"{what} loopt")
            detail.set_text(f"{run.phase_label} · {minutes}:{seconds:02d}")
            look.set_text("Bekijk voortgang")
            return
        name, text = _RUN_RESULT[run.state]
        icon.set_name(name)
        title.set_text(f"{what} {text}")
        # Bij de demo zegt zo'n waarschuwing niets: die data is verzonnen.
        check = run.state == "success" and not STATE.is_demo
        problems = overridden_problems(run.lines) if check else []
        if problems:
            # Wie de pagina Uitvoeren had verlaten, mist anders deze waarschuwing.
            icon.set_name("warning_amber")
            more = f" En nog {len(problems) - 1}." if len(problems) > 1 else ""
            detail.set_text(f"De controle vond een probleem in je data: {problems[0]}.{more}")
        else:
            detail.set_text("")
        look.set_text("Bekijk resultaten")
        look.set_visibility(run.state == "success")

    _tick()
    ui.timer(1.0, _tick)


@contextmanager
def page_shell(active: str, title: str) -> Iterator[None]:
    """Render de header + zijbalk en yield de content.

    Args:
        active: Route van de actieve pagina.
        title: Titel in de header en in het browsertabblad.
    """
    style.apply()
    ui.page_title(f"{title} · Studentprognose")
    ui.add_body_html(_PRESENT_SCRIPT)
    drawer = _drawer(active)
    _header(title, drawer)
    _feedback_button(active)
    _present_bar()

    with (
        ui.column()
        .classes("sp-page w-full mx-auto px-6 pt-2 pb-24 gap-4")
        .props("role=main")
    ):
        _run_bar(active)
        # Keuze over foutmeldingen overnemen in een project zonder keuze (#336).
        from gui.components.consent import sync_active_project

        sync_active_project()
        yield
