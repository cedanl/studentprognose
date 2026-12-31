"""Vergelijken met één hogeschool: van verzoek tot gesprek.

Voorbeeldpagina met verzonnen cijfers. Je speelt beide kanten: eerst vraag je als
Hogeschool A, daarna beslis je als de ander. De regels staan in :mod:`gui.samen_verzoek`.
"""

from __future__ import annotations

from collections.abc import Callable

from nicegui import ui

from gui import nav, theme
from gui import samen_data as data
from gui import samen_verzoek as verzoek
from gui.components import samen
from gui.components.layout import page_shell
from gui.components.states import empty_state
from gui.state import STATE

ROUTE = "/samen/verzoek"
_MIRROR = "/samen/spiegel"

_STEPS = ("Kiezen", "Antwoord", "Samen inzien", "Gesprek")
_STEP_OF = {
    verzoek.DRAFT: 0,
    verzoek.SENT: 1,
    verzoek.DECLINED: 1,
    verzoek.SHARED: 2,
    verzoek.PLANNED: 3,
}

CSS = f"""
.sp-role {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 10px 20px; width: 100%; padding: 14px 20px; border-radius: 18px; }}
.sp-role.is-a {{ background: {theme.TINT_BLUE}; }}
.sp-role.is-b {{ background: {theme.NPULS_PINK}; }}
/* Alleen een landingsplek voor de focus na een stap; de knoppen houden hun eigen rand. */
.sp-exchange {{ scroll-margin-top: 76px; }}
.sp-exchange:focus, .sp-exchange:focus-visible {{ outline: none !important; }}
.sp-journey .sp-step.is-active .sp-step-dot {{ animation: none; }}
.sp-partner {{ all: unset; box-sizing: border-box; cursor: pointer; display: flex; align-items: center;
  gap: 14px; width: 100%; padding: 14px 16px; border: 1px solid {theme.LINE}; border-radius: 14px; }}
.sp-partner:hover {{ border-color: {theme.PRIMARY}; }}
.sp-partner:focus-visible {{ outline: 2px solid {theme.PRIMARY}; outline-offset: 2px; }}
.sp-partner[aria-pressed="true"] {{ background: {theme.TINT_BLUE}80; border-color: {theme.PRIMARY};
  box-shadow: inset 0 0 0 1px {theme.PRIMARY}; }}
.sp-give {{ display: grid; width: 100%; grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr) minmax(0, 1fr);
  font-size: 14px; }}
.sp-give > * {{ padding: 9px 10px; border-top: 1px solid {theme.LINE}; overflow-wrap: anywhere; }}
.sp-give > .head {{ border-top: 0; font-weight: 700; }}
.sp-give > .num {{ font-variant-numeric: tabular-nums; }}
.sp-give > .off {{ color: {theme.MUTED}; }}
.sp-duo {{ display: grid; width: 100%; gap: 6px 16px; align-items: center;
  grid-template-columns: minmax(0, 11rem) minmax(0, 1fr); }}
.sp-duo .sp-cmp-track {{ height: 46px; }}
.sp-duo .sp-cmp-you {{ top: 15px; }}
.sp-duo-other {{ position: absolute; top: 16px; width: 14px; height: 14px; margin-left: -7px;
  transform: rotate(45deg); border-radius: 3px; background: {theme.NPULS_PINK}; border: 2px solid {theme.INK}; }}
.sp-quote {{ border-left: 4px solid {theme.PRIMARY}; padding: 4px 0 4px 16px; font-size: 18px;
  font-weight: 600; line-height: 1.4; overflow-wrap: anywhere; }}
.sp-stories {{ display: grid; width: 100%; gap: 12px; grid-template-columns: repeat(2, minmax(0, 1fr)); }}
@media (max-width: 599px) {{
  .sp-stories {{ grid-template-columns: minmax(0, 1fr); }}
  .sp-duo {{ grid-template-columns: minmax(0, 1fr); }}
  .sp-give {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .sp-give > .head:first-child {{ display: none; }}
  .sp-give > * {{ padding: 2px 8px 12px 0; }}
  .sp-give > :not(.head):not(.item) {{ border-top: 0; }}
  .sp-give > .item {{ grid-column: 1 / -1; padding: 12px 0 4px; }}
}}
"""


def create() -> None:
    """Registreer de route ``/samen/verzoek``."""
    nav.register_route(ROUTE)

    @ui.page(ROUTE)
    def request_page(opleiding: str = "") -> None:
        ui.add_css(samen.CSS)
        ui.add_css(CSS)
        # De Ruilspiegel blijft actief in het menu: daar begint deze route.
        with page_shell(active=_MIRROR, title="Vergelijken met een hogeschool"):
            samen.page_intro(
                "Vergelijken met een hogeschool",
                "Vraag een andere hogeschool om elkaars cijfers te bekijken. Jullie zien "
                "allebei evenveel, of allebei niets.",
            )
            if not STATE.mirror_shared:
                empty_state(
                    icon="lock",
                    title="Open eerst de Ruilspiegel",
                    message=(
                        "Je kunt pas met een hogeschool vergelijken als je zelf meedoet. "
                        "Geef om te krijgen."
                    ),
                    action_label="Naar de Ruilspiegel",
                    on_action=lambda: ui.navigate.to(_MIRROR),
                )
                return
            _RequestView(_open_request(opleiding))


def _open_request(name: str) -> verzoek.Request:
    """Het lopende verzoek, of een nieuw verzoek voor de gekozen opleiding."""
    current = STATE.exchange
    if current is not None and (current.is_running or name in ("", current.programme)):
        return current
    programme = data.programme_by_name(name) or data.ordered_programmes()[0]
    STATE.exchange = verzoek.Request(programme.name, verzoek.suggested_question(programme))
    return STATE.exchange


class _RequestView:
    """Tekent per stand van het verzoek wat de gekozen hogeschool ziet."""

    def __init__(self, request: verzoek.Request) -> None:
        self._request = request
        programme = data.programme_by_name(request.programme)
        assert programme is not None  # het verzoek is met een bestaande opleiding gemaakt
        self._programme = programme
        self._as_other = False
        self._agreed: set[str] = set()
        self._body = ui.column().classes("w-full gap-4 sp-exchange").props("tabindex=-1")
        self._render()

    # --- Kader ---------------------------------------------------------------

    @property
    def _other(self) -> str:
        return self._request.partner.name if self._request.partner else "de ander"

    def _render(self) -> None:
        self._body.clear()
        with self._body:
            self._render_steps()
            if self._request.status != verzoek.DRAFT:
                self._render_role()
            {
                verzoek.DRAFT: self._render_draft,
                verzoek.SENT: self._render_sent,
                verzoek.DECLINED: self._render_declined,
                verzoek.SHARED: self._render_open,
                verzoek.PLANNED: self._render_open,
                verzoek.STOPPED: self._render_stopped,
            }[self._request.status]()
            self._render_footer()

    def _render_steps(self) -> None:
        stopped = self._request.status == verzoek.STOPPED
        # Gestopt zonder gesprek: dan is de laatste stap niet gezet.
        current = (
            (4 if self._request.meeting else 3) if stopped else _STEP_OF[self._request.status]
        )
        parts = []
        for i, name in enumerate(_STEPS):
            done, active = i < current, i == current and not stopped
            if i:
                parts.append(f'<div class="sp-step-line {"is-done" if i < current or active else ""}"></div>')
            state = "is-done" if done else "is-active" if active else ""
            here = ' aria-current="step"' if active else ""
            parts.append(
                f'<div class="sp-step {state}"{here}><div class="sp-step-dot">'
                f"{'✓' if done else i + 1}</div><span>{name}</span></div>"
            )
        ui.html(f'<div class="sp-steps">{"".join(parts)}</div>', sanitize=False).classes(
            "w-full sp-journey"
        ).style("max-width:640px")

    def _render_role(self) -> None:
        """Laat altijd zien door wiens ogen je kijkt, met een knop om te wisselen."""
        me = self._other if self._as_other else verzoek.ME
        with ui.element("div").classes(f"sp-role {'is-b' if self._as_other else 'is-a'}"):
            with ui.row().classes("items-center gap-3 no-wrap"):
                ui.icon("visibility").classes("text-lg")
                with ui.column().classes("gap-0"):
                    ui.label(f"Je kijkt nu als {me}").classes("font-semibold")
                    ui.label(
                        "Je speelt nu de ander" if self._as_other else "Dit is jouw hogeschool"
                    ).classes("text-sm")
            with ui.row().classes("gap-2").props('role=group aria-label="Kijk als"'):
                for name, as_other in ((verzoek.ME, False), (self._other, True)):
                    active = as_other == self._as_other
                    ui.button(
                        name, color=None, on_click=lambda o=as_other: self._look_as(o)
                    ).props(f"flat dense aria-pressed={'true' if active else 'false'}").classes(
                        "sp-seg" + (" is-on" if active else "")
                    )

    def _look_as(self, as_other: bool) -> None:
        self._as_other = as_other
        self._show()

    def _show(self) -> None:
        """Teken het nieuwe scherm en breng het in beeld, ook voor toetsenbord en schermlezer."""
        self._render()
        with self._body:  # de geklikte knop bestaat na het tekenen niet meer
            ui.run_javascript(
                f"setTimeout(() => {{ const e = getHtmlElement({self._body.id}); "
                "if (!e) return; e.focus({preventScroll: true}); "
                "if (e.getBoundingClientRect().top < 0) e.scrollIntoView(); }, 50)"
            )

    def _step(self, action: Callable[[], bool]) -> None:
        """Zet een stap. Was een ander tabblad je voor, dan zie je gewoon de nieuwe stand."""
        action()
        self._show()

    def _plan(self, slot: str) -> None:
        # Niet verspringen: de bevestiging komt op de plek waar je net klikte.
        self._request.plan(slot)
        self._render()

    def _render_footer(self) -> None:
        with ui.row().classes("items-center gap-2 mt-2"):
            ui.button("Terug naar de Ruilspiegel", icon="arrow_back").props(
                "flat dense color=grey-9"
            ).on_click(lambda: ui.navigate.to(_MIRROR))
            if self._request.status != verzoek.DRAFT:
                ui.button("Opnieuw beginnen", icon="replay", on_click=self._restart).props(
                    "flat dense color=grey-9"
                )

    def _restart(self) -> None:
        STATE.exchange = None
        self._request = _open_request(self._programme.name)
        self._as_other = False
        self._agreed = set()
        self._show()

    # --- Stap 1: kiezen en vragen ----------------------------------------------

    def _render_draft(self) -> None:
        request = self._request
        with ui.element("div").classes("sp-cmp-two is-gate"):
            with ui.card().classes("w-full gap-3"):
                ui.label("Met wie wil je vergelijken?").classes("text-lg font-semibold")
                ui.label(
                    f"Deze hogescholen hebben ook {self._programme.name} en willen gevonden "
                    "worden. Hun cijfers zie je pas na akkoord."
                ).classes("text-sm").style(f"color:{theme.MUTED}")
                self._partner_buttons: dict[str, ui.element] = {}
                for partner in verzoek.partners(self._programme):
                    self._render_partner(partner)
                hidden = verzoek.hidden_partners(self._programme)
                with ui.row().classes("items-center gap-2 no-wrap mt-1"):
                    ui.icon("lock").classes("text-sm").style(f"color:{theme.MUTED}")
                    ui.label(
                        f"{hidden} andere {'hogeschool wil' if hidden == 1 else 'hogescholen willen'} "
                        "niet gevonden worden."
                    ).classes("text-sm").style(f"color:{theme.MUTED}")
            with ui.card().classes("w-full gap-4"):
                ui.label("Je verzoek").classes("text-lg font-semibold")
                ui.textarea(
                    "Je vraag",
                    value=request.question,
                    on_change=lambda e: setattr(request, "question", e.value or ""),
                ).props(f"outlined autogrow counter maxlength={verzoek.MAX_QUESTION}").classes(
                    "w-full"
                )
                with ui.column().classes("w-full gap-1"):
                    ui.label("Dit delen jullie allebei").classes("text-sm font-semibold")
                    mine = verzoek.own_figures(self._programme)
                    for item, label in verzoek.ITEMS.items():
                        ui.checkbox(
                            label,
                            value=item in request.items,
                            on_change=lambda e, i=item: self._toggle(request.items, i, e.value),
                        ).props("dense").classes("mt-1")
                        ui.label(
                            " · ".join(f"{k}: {v}" if item != verzoek.STORY else v
                                       for k, v in mine.lines(item))
                        ).classes("text-sm").style(f"color:{theme.MUTED}; padding-left:27px")
                ui.select(
                    {d: f"{d} dagen" for d in verzoek.PERIODS},
                    value=request.days,
                    label="Zo lang blijft het open",
                    on_change=lambda e: setattr(request, "days", e.value),
                ).props("outlined dense").classes("w-full")
                self._error = ui.label("").classes("sp-error").props("role=alert")
                self._error.set_visibility(False)
                ui.button("Verstuur verzoek", icon="send", on_click=self._send).props(
                    "unelevated size=16px"
                )

    def _render_partner(self, partner: verzoek.Partner) -> None:
        chosen = self._request.partner == partner
        button = ui.element("button").classes("sp-partner").props(
            f'type=button aria-pressed="{"true" if chosen else "false"}"'
        )
        button.on("click", lambda p=partner: self._choose(p))
        self._partner_buttons[partner.name] = button
        with button:
            with ui.element("div").classes("sp-tile").style(
                f"background:{theme.NPULS_PINK}; color:{theme.INK}; font-weight:700"
            ):
                ui.label(partner.name[-1])
            with ui.column().classes("gap-0"):
                ui.label(partner.name).classes("font-semibold")
                ui.label(partner.profile).classes("text-sm").style(f"color:{theme.MUTED}")

    def _choose(self, partner: verzoek.Partner) -> None:
        self._request.partner = partner
        for name, button in self._partner_buttons.items():
            button.props(f'aria-pressed="{"true" if name == partner.name else "false"}"')
        self._error.set_visibility(False)

    @staticmethod
    def _toggle(items: set[str], item: str, on: bool) -> None:
        (items.add if on else items.discard)(item)

    def _send(self) -> None:
        if self._request.status == verzoek.DRAFT and (problem := self._request.problem):
            self._error.set_text(problem)
            self._error.set_visibility(True)
            return
        self._agreed = set(self._request.items)
        self._request.send()
        self._show()

    # --- Stap 2: antwoord ------------------------------------------------------

    def _render_sent(self) -> None:
        if self._as_other:
            self._render_decision()
            return
        with ui.card().classes("w-full gap-4"):
            with ui.row().classes("items-center gap-4 no-wrap"):
                ui.icon("hourglass_top").classes("sp-tile").style(
                    f"background:{theme.NPULS_YELLOW}; color:{theme.PRIMARY}"
                )
                with ui.column().classes("gap-0"):
                    ui.label(f"Wacht op antwoord van {self._other}").classes(
                        "text-lg font-semibold"
                    )
                    ui.label("Tot die tijd ziet niemand cijfers van de ander.").classes(
                        "text-sm"
                    )
            self._quote()
            with ui.row().classes("items-center gap-3"):
                ui.button(
                    f"Speel {self._other} en beslis",
                    icon="arrow_forward",
                    on_click=lambda: self._look_as(True),
                ).props("unelevated size=16px")
                ui.button(
                    "Trek verzoek in", on_click=lambda: self._step(self._request.withdraw)
                ).props("flat color=grey-9")

    def _quote(self) -> None:
        with ui.element("div").classes("sp-quote"):
            ui.label(self._request.question)

    def _render_decision(self) -> None:
        request = self._request
        assert request.partner is not None
        if not self._agreed:
            self._agreed = set(request.items)
        with ui.element("div").classes("sp-cmp-two"):
            with ui.card().classes("w-full gap-4"):
                ui.label(f"{verzoek.ME} wil met jullie vergelijken").classes(
                    "text-2xl font-bold"
                ).style("letter-spacing:-.02em").props("role=heading aria-level=2")
                ui.label(
                    f"Opleiding: {self._programme.name}. De vergelijking blijft {request.days} "
                    "dagen open."
                ).classes("text-sm")
                self._quote()
                with ui.column().classes("w-full gap-1"):
                    ui.label("Dit gaan jullie delen").classes("font-semibold")
                    ui.label(
                        "Zet uit wat je niet wilt delen. Je ziet het dan ook niet van de ander."
                    ).classes("text-sm").style(f"color:{theme.MUTED}")
                self._give = ui.element("div").classes("sp-give")
                self._render_give()
                self._error = ui.label("").classes("sp-error").props("role=alert")
                self._error.set_visibility(False)
                with ui.row().classes("items-center gap-3"):
                    ui.button("Akkoord", icon="check", on_click=self._accept).props(
                        "unelevated size=16px"
                    )
                    ui.button(
                        "Nu niet", on_click=lambda: self._step(request.decline)
                    ).props("outline size=16px")
                ui.label(
                    f"Kies je 'Nu niet', dan hoef je niets uit te leggen. {verzoek.ME} ziet "
                    "alleen dat je nu niet meedoet."
                ).classes("text-sm").style(f"color:{theme.MUTED}")
            with ui.column().classes("w-full gap-4"):
                samen.question("Zou jij hier op akkoord klikken? Wat heb je daarvoor nodig?")
                with ui.card().classes("w-full gap-3"):
                    ui.label("Afspraken").classes("text-lg font-semibold")
                    for rule in (
                        "Jullie zien allebei evenveel.",
                        "Het gaat alleen over deze ene opleiding.",
                        f"Na {request.days} dagen stopt het vanzelf.",
                        "Je kunt altijd eerder stoppen.",
                    ):
                        with ui.row().classes("items-start gap-3 no-wrap"):
                            ui.icon("check").classes("text-sm mt-1").style(
                                f"color:{theme.PRIMARY}"
                            )
                            ui.label(rule).classes("text-sm")

    def _render_give(self) -> None:
        """Links de keuze, daarnaast wat jij geeft; de cijfers van A blijven dicht."""
        request = self._request
        assert request.partner is not None
        ours = verzoek.partner_figures(self._programme, request.partner)
        self._give.clear()
        with self._give:
            for text in ("Onderdeel", "Dit geef je", "Dit krijg je"):
                ui.label(text).classes("head")
            for item, label in verzoek.ITEMS.items():
                if item not in request.items:
                    continue
                on = item in self._agreed
                with ui.element("div").classes("item"):
                    ui.checkbox(
                        label, value=on, on_change=lambda e, i=item: self._agree(i, e.value)
                    ).props("dense")
                with ui.element("div").classes("num" + ("" if on else " off")):
                    if on:
                        for name, value in ours.lines(item):
                            ui.label(value if item == verzoek.STORY else f"{name}: {value}")
                    else:
                        ui.label("Niets")
                with ui.row().classes("items-center gap-2 no-wrap" + ("" if on else " off")):
                    if on:
                        ui.icon("lock").classes("text-sm")
                        ui.label("Hetzelfde, na akkoord")
                    else:
                        ui.label("Niets")

    def _agree(self, item: str, on: bool) -> None:
        self._toggle(self._agreed, item, on)
        self._error.set_visibility(False)
        self._render_give()

    def _accept(self) -> None:
        if self._request.status == verzoek.SENT and not self._agreed:
            self._error.set_text("Laat minstens één onderdeel aan staan, of kies 'Nu niet'.")
            self._error.set_visibility(True)
            return
        self._request.accept(self._agreed)
        self._show()

    def _render_declined(self) -> None:
        if self._as_other:
            title = "Je doet nu niet mee"
            text = (
                f"{verzoek.ME} ziet alleen dat je nu niet meedoet. Er zijn geen cijfers "
                "gedeeld."
            )
        else:
            title = f"{self._other} doet nu niet mee"
            text = (
                "Dat kan, en een reden is niet nodig. Er zijn geen cijfers gedeeld. Het "
                "groepscijfer in de Ruilspiegel blijf je gewoon zien."
            )
        self._closing_card("remove", title, text)
        samen.question("Wat zou een hogeschool nodig hebben om later wél mee te doen?")

    def _closing_card(self, icon: str, title: str, text: str) -> None:
        with ui.card().classes("w-full gap-4"):
            with ui.row().classes("items-start gap-4 no-wrap"):
                ui.icon(icon).classes("sp-tile").style(
                    f"background:{theme.SURFACE}; color:{theme.INK}"
                )
                with ui.column().classes("gap-1"):
                    ui.label(title).classes("text-lg font-semibold")
                    ui.label(text).classes("text-sm").style("max-width:70ch; line-height:1.6")
            if not self._as_other:
                ui.button(
                    "Vraag een andere hogeschool", icon="groups", on_click=self._restart
                ).props("unelevated")

    # --- Stap 3 en 4: samen inzien en gesprek -------------------------------------

    def _render_open(self) -> None:
        request = self._request
        figures = request.visible_figures(self._programme)
        assert figures is not None  # alleen getekend als het verzoek open is
        mine, theirs = figures
        rows = verzoek.summary(mine, theirs, request.items)
        samen.shared_bar(
            f"Jullie zien nu allebei precies hetzelfde, nog {request.days} dagen.",
            lambda: self._step(request.stop),
            button="Stop met delen",
            icon="close",
        )
        if request.trimmed:
            names = ", ".join(f"'{verzoek.ITEMS[i]}'" for i in verzoek.ITEMS if i in request.trimmed)
            with ui.row().classes("items-center gap-2 no-wrap"):
                ui.icon("info").classes("text-lg").style(f"color:{theme.INFO}")
                ui.label(f"{self._other} deelt niet: {names}. Jullie zien dit dus allebei niet.").classes(
                    "text-sm"
                )
        headline = rows[-1] if rows else None
        samen.conclusion(
            verzoek.conclusion(mine, theirs, request.items),
            [
                (verzoek.ME, data.fmt_pct(headline[1])),
                (self._other, data.fmt_pct(headline[2])),
            ]
            if headline
            else [],
        )
        with ui.element("div").classes("sp-cmp-two"):
            with ui.card().classes("w-full gap-4"):
                ui.label(f"{self._programme.name}, naast elkaar").classes("text-lg font-semibold")
                if rows:
                    self._render_duo(rows)
                    self._render_numbers(mine, theirs)
                if verzoek.STORY in request.items:
                    self._render_stories(mine, theirs)
            self._render_talk(mine, theirs)

    def _render_duo(self, rows: list[tuple[str, int, int]]) -> None:
        with ui.row().classes("items-center gap-x-5 gap-y-1"):
            for shape, name in (
                (f"width:14px;height:14px;border-radius:50%;background:{theme.PRIMARY}", verzoek.ME),
                (
                    "width:12px;height:12px;border-radius:3px;transform:rotate(45deg);"
                    f"background:{theme.NPULS_PINK};border:2px solid {theme.INK}",
                    self._other,
                ),
            ):
                with ui.row().classes("items-center gap-2 no-wrap text-xs"):
                    ui.element("span").style(f"{shape};flex:none")
                    ui.label(name)
            ui.label("Verschil met vorig jaar").classes("text-xs").style(f"color:{theme.MUTED}")
        with ui.element("div").classes("sp-duo"):
            for label, a, b in rows:
                ui.label(label).classes("sp-cmp-name")
                track = ui.html(samen.duo_html(a, b), sanitize=False).classes("sp-cmp-track")
                with track:
                    ui.tooltip(f"{verzoek.ME} {data.fmt_pct(a)}, {self._other} {data.fmt_pct(b)}")
            ui.element("span").classes("max-sm:hidden")
            samen.axis_labels()

    def _render_numbers(self, mine: verzoek.Figures, theirs: verzoek.Figures) -> None:
        rows = []
        for item in (verzoek.APPLICANTS, verzoek.INTAKE):
            if item in self._request.items:
                pairs = zip(mine.lines(item), theirs.lines(item), strict=True)
                rows += [[label, a, b] for (label, a), (_label, b) in pairs]
        samen.data_table(["", verzoek.ME, self._other], rows)

    def _render_stories(self, mine: verzoek.Figures, theirs: verzoek.Figures) -> None:
        with ui.column().classes("w-full gap-2"):
            ui.label("Wat jullie zelf doen").classes("text-sm font-semibold")
            with ui.element("div").classes("sp-stories"):
                for name, story, color in (
                    (verzoek.ME, mine.story, theme.TINT_BLUE),
                    (self._other, theirs.story, theme.TINT_PINK),
                ):
                    with ui.element("div").classes("p-4").style(
                        f"background:{color}; border-radius:14px"
                    ):
                        ui.label(name).classes("text-sm font-semibold")
                        ui.label(story).classes("text-sm").style("line-height:1.5")

    def _render_talk(self, mine: verzoek.Figures, theirs: verzoek.Figures) -> None:
        request = self._request
        with ui.card().classes("w-full gap-4"):
            planned = request.status == verzoek.PLANNED
            if planned:
                with ui.row().classes("items-center gap-3 no-wrap"):
                    ui.icon("check_circle").classes("text-2xl").style(f"color:{theme.POSITIVE}")
                    with ui.column().classes("gap-0"):
                        ui.label("Jullie gesprek staat").classes("text-lg font-semibold")
                        ui.label(f"Volgende week {request.meeting}").classes("text-sm")
            else:
                ui.label("Praat erover").classes("text-lg font-semibold")
                ui.label("De cijfers zijn het begin. Het gesprek is het doel.").classes("text-sm")
            with ui.element("div").classes("w-full p-4").style(
                f"background:{theme.TINT_YELLOW}; border-radius:14px"
            ):
                ui.label("Vragen voor het gesprek").classes("text-sm font-semibold mb-2")
                with ui.column().classes("gap-2"):
                    points = [request.question, *verzoek.talking_points(mine, theirs, request.items)]
                    for i, point in enumerate(points, 1):
                        with ui.row().classes("items-start gap-3 no-wrap"):
                            ui.label(str(i)).classes("text-sm font-bold").style("flex:none; width:1ch")
                            ui.label(point).classes("text-sm").style(
                                "line-height:1.5; overflow-wrap:anywhere"
                            )
            if not planned:
                with ui.column().classes("w-full gap-2"):
                    ui.label("Kies een moment, volgende week").classes("text-sm font-semibold")
                    for slot in verzoek.SLOTS:
                        ui.button(
                            slot,
                            icon="calendar_month",
                            on_click=lambda s=slot: self._plan(s),
                        ).props("outline").classes("w-full")
            else:
                ui.label(
                    f"Na {request.days} dagen stopt het delen vanzelf. Langer kan alleen als "
                    "jullie allebei akkoord gaan."
                ).classes("text-sm").style(f"color:{theme.MUTED}")

    def _render_stopped(self) -> None:
        self._closing_card(
            "check",
            "Het delen is gestopt",
            "Jullie zien elkaars cijfers niet meer. Wat iemand al heeft gezien, kun je niet "
            "terugnemen. Maak daar dus vooraf afspraken over.",
        )
        samen.question("Welke afspraken wil je op papier hebben voordat je dit echt doet?")
