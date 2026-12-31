"""Bouwstenen van de voorbeeldpagina's Ruilspiegel en Landelijk beeld.

Beide pagina's gebruiken dezelfde beeldtaal: een blauwe stip is jouw prognose en een
grijze streep is de groep. Een afwijking is geen fout, dus krijgt geen statuskleur.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from nicegui import ui

from gui import samen_data as data
from gui import theme

#: Bereik van de as in procenten; ruim genoeg voor alle voorbeeldcijfers.
AXIS_MAX = 20
_TICKS = (-20, -10, 0, 10, 20)

CSS = f"""
.sp-cmp {{ all: unset; box-sizing: border-box; display: grid; width: 100%; min-height: 48px;
  grid-template-columns: minmax(0, 11.5rem) minmax(0, 1fr) 8.5rem; align-items: center; gap: 4px 16px;
  padding: 4px 12px; border-radius: 12px; }}
button.sp-cmp {{ cursor: pointer; }}
button.sp-cmp:hover {{ background: {theme.PAGE}; }}
button.sp-cmp:focus-visible {{ outline: 2px solid {theme.PRIMARY}; outline-offset: -2px; }}
button.sp-cmp[aria-pressed="true"] {{ background: {theme.TINT_BLUE}80; }}
button.sp-cmp[aria-pressed="true"] .sp-cmp-name {{ font-weight: 700; }}
.sp-cmp-name {{ font-size: 14px; font-weight: 500; line-height: 1.3; }}
.sp-cmp-track {{ position: relative; height: 32px; }}
.sp-cmp-track i {{ position: absolute; }}
.sp-cmp-grid {{ top: 0; bottom: 0; width: 1px; background: {theme.LINE}; }}
.sp-cmp-grid.zero {{ background: {theme.SUBTLE}; }}
.sp-cmp-band {{ top: 9px; height: 14px; border-radius: 7px; background: {theme.HISTORY}; opacity: .6; }}
.sp-cmp-mid {{ top: 3px; height: 26px; width: 4px; margin-left: -2px; border-radius: 2px;
  background: {theme.HISTORY_LAST}; }}
.sp-cmp-you {{ top: 8px; width: 16px; height: 16px; margin-left: -8px; border-radius: 50%;
  background: {theme.PRIMARY}; box-shadow: 0 0 0 2px #fff; }}
.sp-cmp-tick {{ position: absolute; transform: translateX(-50%); font-size: 12px; color: {theme.MUTED}; }}
.sp-cmp-two {{ display: grid; width: 100%; gap: 16px; align-items: start;
  grid-template-columns: minmax(0, 1.7fr) minmax(0, 1fr); }}
.sp-cmp-two > * {{ min-width: 0; }}
.sp-cmp-two.is-gate {{ grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr); align-items: stretch; }}
.sp-cmp-blur {{ filter: blur(5px); }}
.sp-cmp-table th, .sp-cmp-table td {{ padding: 5px 8px !important; }}
.sp-cmp-table th {{ white-space: normal !important; vertical-align: bottom; line-height: 1.3; }}
@media (max-width: 1240px) {{
  .sp-cmp-two, .sp-cmp-two.is-gate {{ grid-template-columns: minmax(0, 1fr); }}
}}
@media (max-width: 599px) {{
  .sp-cmp {{ grid-template-columns: minmax(0, 1fr) auto; padding: 6px 8px; }}
  .sp-cmp-table th, .sp-cmp-table td {{ padding: 6px 4px !important; }}
  .sp-cmp-table td:first-child {{ white-space: normal; }}
  .sp-cmp > .sp-cmp-track {{ grid-column: 1 / -1; grid-row: 2; }}
}}
"""

#: Positie → icoon. Bewust geen groen of oranje: afwijken is niet goed of fout.
_POSITION_ICON = {
    data.IN_LINE: "check",
    data.ABOVE: "trending_up",
    data.BELOW: "trending_down",
    data.HIDDEN: "lock",
}


def page_intro(title: str, subtitle: str) -> None:
    """Paginatitel met daaronder dat alles op deze pagina verzonnen is."""
    from gui.components.states import section_title

    section_title(title, subtitle)
    with ui.row().classes("w-full items-center gap-3 no-wrap px-4 py-3").style(
        f"background:{theme.TINT_YELLOW}; border-radius:14px"
    ):
        ui.icon("science").classes("text-lg").style(f"color:{theme.PRIMARY}")
        ui.label(
            "Dit is een voorbeeld. Alle cijfers en instellingen zijn verzonnen en er wordt "
            "niets verstuurd."
        ).classes("text-sm")


def _x(value: float) -> float:
    """Plek op de as in procenten, met marge zodat een stip aan de rand heel blijft."""
    clamped = max(-AXIS_MAX, min(AXIS_MAX, value))
    return round(4 + (clamped + AXIS_MAX) / (2 * AXIS_MAX) * 92, 2)


def track_html(
    mine: int | None, mid: int | None, low: int | None = None, high: int | None = None
) -> str:
    """Eén as met de groep (grijs) en jouw prognose (blauw). Bevat alleen getallen."""
    parts = [
        f'<i class="sp-cmp-grid{" zero" if tick == 0 else ""}" style="left:{_x(tick)}%"></i>'
        for tick in _TICKS
    ]
    if low is not None and high is not None:
        width = round(_x(high) - _x(low), 2)
        parts.append(f'<i class="sp-cmp-band" style="left:{_x(low)}%;width:{width}%"></i>')
    if mid is not None:
        parts.append(f'<i class="sp-cmp-mid" style="left:{_x(mid)}%"></i>')
    if mine is not None:
        parts.append(f'<i class="sp-cmp-you" style="left:{_x(mine)}%"></i>')
    return "".join(parts)


def duo_html(mine: int, other: int) -> str:
    """Eén as met twee instellingen: een stip en een ruit. Bevat alleen getallen."""
    low, high = sorted((_x(mine), _x(other)))
    # Bijna gelijk: zet ze boven elkaar, anders verdwijnt de ruit achter de stip.
    near = high - low < 7
    other_top, mine_top = (";top:5px", ";top:25px") if near else ("", "")
    link = (
        f'<i style="left:{low}%;width:{high - low:.2f}%;top:21px;height:4px;'
        f'background:{theme.HISTORY}"></i>'
    )
    return (
        track_html(None, None)
        + ("" if near else link)
        + f'<i class="sp-duo-other" style="left:{_x(other)}%{other_top}"></i>'
        + f'<i class="sp-cmp-you" style="left:{_x(mine)}%{mine_top}"></i>'
    )


def axis_labels() -> None:
    """De percentages onder een as."""
    with ui.element("div").classes("sp-cmp-track").style("height:18px").props("aria-hidden=true"):
        for tick in _TICKS:
            ui.label(data.fmt_pct(tick)).classes("sp-cmp-tick").style(f"left:{_x(tick)}%")


def _axis() -> None:
    with ui.element("div").classes("sp-cmp").style("min-height:20px;"):
        ui.element("span")
        axis_labels()


def legend(group: str, *, own: bool = True, band: bool = False) -> None:
    """Legenda in dezelfde vormen als de grafiek."""
    items = []
    if own:
        items.append(("Jij", f"width:14px;height:14px;border-radius:50%;background:{theme.PRIMARY}"))
    items.append((group, f"width:4px;height:18px;border-radius:2px;background:{theme.HISTORY_LAST}"))
    if band:
        items.append(
            (
                "Middelste helft van de groep",
                f"width:26px;height:12px;border-radius:6px;background:{theme.HISTORY};opacity:.6",
            )
        )
    with ui.row().classes("items-center gap-x-5 gap-y-1 px-3"):
        for text, shape in items:
            with ui.row().classes("items-center gap-2 no-wrap text-xs"):
                ui.element("span").style(f"{shape};flex:none")
                ui.label(text)


@dataclass(frozen=True)
class CompareRow:
    """Eén klikbare regel: jij tegenover de groep."""

    name: str
    position: str
    verdict: str
    mine: int | None
    mid: int | None
    low: int | None = None
    high: int | None = None


class CompareList:
    """Klikbare lijst waarin precies één regel gekozen is."""

    def __init__(self, rows: list[CompareRow], on_select: Callable[[str], None]) -> None:
        self._on_select = on_select
        self._buttons: dict[str, ui.element] = {}
        with ui.column().classes("w-full gap-0"):
            for row in rows:
                self._render(row)
            _axis()

    def _render(self, row: CompareRow) -> None:
        button = ui.element("button").classes("sp-cmp").props('type=button aria-pressed="false"')
        button.on("click", lambda name=row.name: self.select(name))
        self._buttons[row.name] = button
        with button:
            ui.label(row.name).classes("sp-cmp-name")
            ui.html(track_html(row.mine, row.mid, row.low, row.high), sanitize=False).classes(
                "sp-cmp-track"
            )
            with ui.row().classes("items-center gap-2 no-wrap"):
                ui.icon(_POSITION_ICON[row.position]).classes("text-sm").style(
                    f"color:{theme.MUTED}"
                )
                ui.label(row.verdict).classes("text-sm whitespace-nowrap")
            parts = [f"Jij {data.fmt_pct(row.mine)}"] if row.mine is not None else []
            parts += [f"groep {data.fmt_pct(row.mid)}"] if row.mid is not None else []
            ui.tooltip(", ".join(parts))

    def select(self, name: str) -> None:
        """Markeer een regel en werk de toelichting bij."""
        for key, button in self._buttons.items():
            button.props(f'aria-pressed="{"true" if key == name else "false"}"')
        self._on_select(name)


def conclusion(text: str, figures: list[tuple[str, str]]) -> None:
    """Gekleurd kopvlak: de conclusie in één zin met de cijfers erbij."""
    with (
        ui.element("section")
        .classes("w-full flex items-center justify-between gap-x-12 gap-y-4 px-8 py-6 max-sm:p-5")
        .style(f"background:{theme.TINT_BLUE}; border-radius:28px")
    ):
        ui.label(text).classes("text-3xl max-sm:text-2xl font-bold").style(
            "letter-spacing:-.02em; line-height:1.2; max-width:21ch"
        ).props("role=heading aria-level=2")
        with ui.row().classes("gap-x-10 gap-y-3 no-wrap max-sm:gap-x-7"):
            for name, value in figures:
                with ui.column().classes("gap-1"):
                    ui.label(value).classes("sp-num font-bold").style(
                        "font-size:clamp(36px, 4vw, 48px); line-height:1"
                    )
                    ui.label(name).classes("text-sm")


def question(text: str = "") -> ui.label:
    """De vraag waarmee het gesprek aan tafel begint; geeft het tekstlabel terug."""
    with ui.element("div").classes("w-full p-4").style(
        f"background:{theme.TINT_YELLOW}; border-radius:14px"
    ):
        with ui.row().classes("items-center gap-2 no-wrap mb-1"):
            ui.icon("chat").classes("text-base").style(f"color:{theme.PRIMARY}")
            ui.label("Bespreek aan tafel").classes("text-sm font-semibold")
        return ui.label(text).classes("text-base font-medium").style("line-height:1.4")


def data_table(columns: list[str], rows: list[list[str]]) -> None:
    """Compacte tabel: eerste kolom links, cijfers rechts."""
    ui.table(
        columns=[
            {"name": str(i), "label": label, "field": str(i), "align": "right" if i else "left"}
            for i, label in enumerate(columns)
        ],
        rows=[{str(i): cell for i, cell in enumerate(row)} for row in rows],
        row_key="0",
        pagination=0,
    ).props("flat dense hide-bottom").classes("w-full sp-cmp-table")


def gate(
    *,
    give: str,
    columns: list[str],
    rows: list[list[str]],
    get: list[str],
    button: str,
    on_share: Callable[[], None],
) -> None:
    """Het slot: links precies wat je geeft, rechts wat je ervoor terugkrijgt."""
    with ui.element("div").classes("sp-cmp-two is-gate"):
        with ui.card().classes("w-full gap-3"):
            ui.label("Dit geef je").classes("text-lg font-semibold")
            ui.label(give).classes("text-sm").style(f"color:{theme.MUTED}")
            data_table(columns, rows)
        with (
            ui.card()
            .classes("w-full gap-4")
            .style(f"border:0; background:{theme.TINT_BLUE}")
        ):
            ui.label("Dit krijg je terug").classes("text-lg font-semibold")
            _locked_preview()
            with ui.column().classes("gap-2"):
                for point in get:
                    with ui.row().classes("items-start gap-3 no-wrap"):
                        ui.icon("check").classes("text-sm mt-1").style(f"color:{theme.PRIMARY}")
                        ui.label(point).classes("text-sm")
            ui.button(button, icon="visibility", on_click=on_share).props("unelevated size=16px")


def _locked_preview() -> None:
    """Vervaagde grafiek met een slot; bevat geen cijfers uit het voorbeeld."""
    with (
        ui.element("div")
        .classes("w-full relative p-4")
        .style("background:#fff; border-radius:14px")
        .props("aria-hidden=true")
    ):
        with ui.element("div").classes("sp-cmp-blur"):
            for mine, mid in ((-14, -3), (6, 2), (-4, -9), (15, 5)):
                ui.html(track_html(mine, mid, mid - 5, mid + 5), sanitize=False).classes(
                    "sp-cmp-track"
                )
        with ui.element("div").classes("absolute-center sp-tile").style(
            f"background:{theme.NPULS_YELLOW}; color:{theme.PRIMARY}"
        ):
            ui.icon("lock")


def shared_bar(
    text: str,
    on_withdraw: Callable[[], None],
    *,
    button: str = "Trek mijn cijfers terug",
    icon: str = "replay",
) -> None:
    """Wat er gedeeld is, met de mogelijkheid om het terug te trekken."""
    with ui.row().classes("w-full items-center justify-between gap-2"):
        with ui.row().classes("items-center gap-2 no-wrap"):
            ui.icon("check_circle").classes("text-lg").style(f"color:{theme.POSITIVE}")
            ui.label(text).classes("text-sm")
        ui.button(button, icon=icon, on_click=on_withdraw).props(
            "flat dense color=grey-9"
        )


def next_page(text: str, button: str, route: str) -> None:
    """Doorsteek naar de andere voorbeeldpagina."""
    with ui.row().classes("w-full items-center gap-4 mt-2"):
        ui.label(text).classes("text-sm")
        ui.button(button, on_click=lambda: ui.navigate.to(route)).props(
            "outline icon-right=arrow_forward"
        )
