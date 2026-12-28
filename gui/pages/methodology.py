"""Zo werkt het: het CWF-model in vier stappen, met een voorbeeld dat je zelf bedient.

De stappen zijn gewone kaarten, zodat ze op een telefoon onder elkaar staan. Het
rekenvoorbeeld volgt de formule van het model; de cijfers zijn verzonnen.
"""

from __future__ import annotations

from nicegui import ui

from gui import nav, results_io, theme
from gui.components.layout import page_shell
from gui.components.states import section_title

DOCS_URL = "https://cedanl.github.io/studentprognose/methodologie/cwf/"

#: Icoon, titel, uitleg en kleuren (vlak, icoon) per stap.
_STEPS = [
    (
        "groups",
        "Aanmeldingen van nu",
        "Hoeveel mensen hebben zich tot deze week aangemeld of ingeschreven?",
        theme.NPULS_YELLOW,
        theme.NPULS_BLUE,
    ),
    (
        "history",
        "Eerdere jaren",
        "Hoeveel studenten begonnen er toen per aanmelding, en hoeveel aanmeldingen waren er "
        "op dit moment al binnen?",
        theme.NPULS_PINK,
        theme.NPULS_BLUE,
    ),
    (
        "tune",
        "Wegen",
        "Vroeg in het seizoen telt de instroom van eerdere jaren zwaar. Later tellen de "
        "aanmeldingen steeds zwaarder.",
        theme.NPULS_GREEN,
        "#000000",
    ),
    (
        "verified",
        "Prognose met marge",
        "Je krijgt een getal, een marge eromheen en een label dat zegt hoe zeker het is.",
        theme.NPULS_BLUE,
        theme.NPULS_YELLOW,
    ),
]

_QUESTIONS = [
    (
        "Wat betekent CWF?",
        "Confidence-weighted forecast: een voorspelling die meeweegt hoe zeker de aanmeldingen "
        "op dat moment zijn. Het model is gebaseerd op het model van Radboud Institutional "
        "Research.",
    ),
    (
        "Wat als een opleiding nieuw is of weinig historie heeft?",
        "Dan leent het model van opleidingen die erop lijken. De marge is dan breder en het "
        "label is meestal Rood.",
    ),
    (
        "Wanneer vertrouw je de prognose niet?",
        "Als er iets verandert dat het model niet kent: een nieuwe selectie, een andere "
        "aanmeldtermijn, een campagne of een opleiding die stopt. Het model gaat ervan uit "
        "dat dit jaar verloopt zoals eerdere jaren.",
    ),
    (
        "Hoe weet je of het model goed is?",
        "Test het bij Benchmark op je eigen gegevens. Je ziet dan per jaar hoe ver het model "
        "ernaast zat, en of dat beter was dan vorig jaar aanhouden.",
    ),
]

_CSS = f"""
.sp-flow {{ display: grid; width: 100%; gap: 36px; grid-template-columns: repeat(4, minmax(0, 1fr)); }}
.sp-flow > div {{ position: relative; background: #fff; border: 1px solid {theme.LINE}; border-radius: 18px; padding: 20px; }}
.sp-flow > div + div::before {{ content: ''; position: absolute; left: -37px; top: 40px; width: 36px; height: 3px;
  background: repeating-linear-gradient(90deg, {theme.PRIMARY} 0 7px, transparent 7px 13px);
  background-size: 13px 3px; animation: sp-run 1s linear infinite; }}
@keyframes sp-run {{ to {{ background-position-x: 13px; }} }}
@media (max-width: 899px) {{
  .sp-flow {{ grid-template-columns: minmax(0, 1fr); gap: 28px; }}
  .sp-flow > div + div::before {{ left: 40px; top: -29px; width: 3px; height: 28px; background:
    repeating-linear-gradient(180deg, {theme.PRIMARY} 0 7px, transparent 7px 13px); }}
}}
.sp-mix {{ display: flex; width: 100%; height: 44px; border-radius: 12px; overflow: hidden; gap: 2px; }}
.sp-mix > div {{ transition: flex-grow .3s ease-out; display: flex; align-items: center; padding: 0 14px;
  font-size: 14px; font-weight: 700; white-space: nowrap; overflow: hidden; min-width: 0; }}
"""

#: Verzonnen voorbeeld: verwachting uit de aanmeldingen, en de instroom van eerdere jaren.
SIGNAL, PRIOR = 460, 380


def example(weight: float) -> float:
    """Prognose in het rekenvoorbeeld bij een gewicht van de aanmeldingen (0–1)."""
    return weight * SIGNAL + (1 - weight) * PRIOR


def create() -> None:
    """Registreer de route ``/methodologie``."""
    nav.register_route("/methodologie")

    @ui.page("/methodologie")
    def methodology_page() -> None:
        ui.add_css(_CSS)
        with page_shell(active="/methodologie", title="Zo werkt het"):
            section_title(
                "Zo komt de prognose tot stand",
                "In vier stappen van aanmelding naar verwachting.",
            )
            with ui.element("div").classes("sp-flow mt-2"):
                for number, (icon, title, text, background, color) in enumerate(_STEPS, 1):
                    with ui.element("div"):
                        ui.icon(icon).classes("sp-tile").style(
                            f"background:{background}; color:{color}"
                        )
                        ui.label(f"{number}. {title}").classes("font-bold mt-3").props(
                            "role=heading aria-level=2"
                        )
                        ui.label(text).classes("text-sm mt-1").style("line-height:1.55")
            _weighing_example()
            section_title("Veelgestelde vragen", level=2)
            with ui.card().classes("w-full gap-0").style("padding:8px 24px"):
                for i, (question, answer) in enumerate(_QUESTIONS):
                    with ui.expansion(question).classes("w-full").style(
                        f"border-top:1px solid {theme.LINE}" if i else ""
                    ):
                        ui.label(answer).classes("text-sm pb-3").style(
                            "max-width:75ch; line-height:1.6"
                        )
            with ui.row().classes("gap-3 flex-wrap items-center"):
                ui.button(
                    "Test het model", icon="leaderboard", on_click=lambda: ui.navigate.to("/benchmark")
                ).props("unelevated")
                with ui.link(target=DOCS_URL, new_tab=True).classes("sp-linkbtn"):
                    ui.icon("open_in_new")
                    ui.label("Lees de volledige uitleg")


def _weighing_example() -> None:
    """Schuif waarmee je zelf ziet wat het wegen doet."""
    with ui.element("section").classes("w-full p-7").style(
        f"background:{theme.TINT_BLUE}; border-radius:28px"
    ):
        ui.label("Voel zelf wat wegen doet").classes("text-xl font-bold").props(
            "role=heading aria-level=2"
        )
        ui.label(
            f"Voorbeeld met verzonnen cijfers. De aanmeldingen wijzen op {SIGNAL} studenten, "
            f"eerdere jaren op {PRIOR}."
        ).classes("text-sm mt-1")
        with ui.row().classes("w-full items-center gap-x-10 gap-y-4 mt-4"):
            with ui.column().classes("gap-0"):
                ui.label("Prognose").classes("text-sm")
                result = ui.label("").classes("sp-num font-bold").style(
                    f"font-size:64px; line-height:1.05; color:{theme.INK}"
                ).props("role=status")
            with ui.column().classes("grow min-w-[260px] gap-2"):
                with ui.element("div").classes("sp-mix"):
                    now = ui.element("div").style(f"background:{theme.PRIMARY}; color:#fff")
                    with now:
                        now_label = ui.label("")
                    earlier = ui.element("div").style(
                        f"background:{theme.NPULS_YELLOW}; color:{theme.INK}"
                    )
                    with earlier:
                        earlier_label = ui.label("")
                slider = ui.slider(min=10, max=100, step=5, value=40).props(
                    'aria-label="Deel van de aanmeldingen dat binnen is, in procenten"'
                )
                with ui.row().classes("w-full justify-between text-xs"):
                    ui.label("Vroeg: nog weinig binnen")
                    ui.label("Laat: bijna alles binnen")

    def _update() -> None:
        weight = slider.value / 100
        result.set_text(results_io.format_count(example(weight)))
        now.style(f"flex:{max(weight, 0.001)} 1 0")
        earlier.style(f"flex:{max(1 - weight, 0.001)} 1 0")
        now_label.set_text(f"{slider.value:.0f}% nu" if weight >= 0.2 else "")
        rest = f"{100 - slider.value:.0f}% eerdere jaren"
        earlier_label.set_text(rest if weight <= 0.65 else "")

    slider.on_value_change(lambda _e: _update())
    _update()
