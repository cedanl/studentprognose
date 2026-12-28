"""Startpagina van de GUI.

Toont voor nieuwe gebruikers de zakelijke meerwaarde van instroom-prognoses
en de voorspelsporen; voor terugkerende gebruikers een projectdashboard
met snelkoppelingen. Bevat ook een één-klik demo die de volledige flow
automatisch met demodata uitvoert in een tijdelijke map.
"""

from __future__ import annotations

import asyncio
import os
import tempfile

from nicegui import ui

from gui import demodata, filtering_io, hosting, nav, theme
from gui.components import hero_chart
from gui.components.layout import page_shell
from gui.components.log_stream import ProcessPanel
from gui.components.progress_card import ProgressCard
from gui.components.states import error_banner
from gui.state import STATE

#: Jaar en weken voor de demo-voorspelling (de demodata dekt 2020–2026).
DEMO_YEAR = "2024"
#: Om de week van begin januari tot na 1 mei, zodat Resultaten het seizoen kan
#: afspelen. Extra weken kosten nauwelijks tijd: het voorbereiden van de data is
#: het langzame deel en gebeurt maar één keer.
DEMO_WEEKS = tuple(range(2, 23, 2))

#: De demo scopt bewust op een subset (Master + Niet-EER) zodat de volledige
#: pipeline in seconden klaar is in plaats van minuten.
_DEMO_FILTERING = {
    "filtering": {"programme": [], "herkomst": ["Niet-EER"], "examentype": ["Master"]}
}

#: Vijf concrete toepassingen van instroom-prognoses — op volgorde van
#: herkenbaarheid voor een beleidsmaker.
_USE_CASES: list[tuple[str, str, str]] = [
    (
        "account_balance",
        "Begroting",
        "Stuur begrotingsposten bij terwijl het nog kan, maanden voor "
        "de studenten er zijn.",
    ),
    (
        "groups",
        "Capaciteit",
        "Plan docenten en zalen op tijd, en zie vroeg of je "
        "tekortkomt.",
    ),
    (
        "lock",
        "Numerus fixus",
        "Bepaal je selectiegrens op data in plaats van op gevoel.",
    ),
    (
        "trending_down",
        "Early warning",
        "Zie een dalende opleiding eerder aankomen, zodat je nog iets kunt doen.",
    ),
    (
        "fact_check",
        "Accreditatie",
        "Onderbouw groeiprognoses kwantitatief voor NVAO-visitaties en jaarverslagen.",
    ),
    (
        "leaderboard",
        "Peer-vergelijking",
        "Vergelijk jouw instellingstrend met vergelijkbare instellingen.",
    ),
]


_CSS = f"""
.sp-hero {{
  position: relative; overflow: hidden; width: 100%; border-radius: 28px;
  background: {theme.NPULS_PINK}; display: grid; align-items: center; gap: 24px;
  grid-template-columns: minmax(0, 1.05fr) minmax(0, 1fr); padding: 48px;
}}
.sp-hero h1 {{ font-size: clamp(30px, 3.6vw, 46px); line-height: 1.08; font-weight: 700;
  letter-spacing: -.035em; margin: 0; }}
@media (max-width: 899px) {{
  .sp-hero {{ grid-template-columns: minmax(0, 1fr); padding: 28px 24px; }}
}}
.sp-uses {{ display: grid; width: 100%; gap: 12px; grid-template-columns: repeat(3, minmax(0, 1fr)); }}
@media (max-width: 899px) {{ .sp-uses {{ grid-template-columns: minmax(0, 1fr); }} }}
.sp-use {{
  all: unset; box-sizing: border-box; cursor: pointer; display: flex; gap: 14px; padding: 18px;
  background: #fff; border: 1px solid {theme.LINE}; border-radius: 18px;
  transition: border-color .15s, transform .15s;
}}
.sp-use:hover {{ border-color: {theme.NPULS_BLUE}; transform: translateY(-2px); }}
.sp-use:focus-visible {{ outline: 2px solid {theme.NPULS_BLUE}; outline-offset: 2px; }}
.sp-tile {{ width: 42px; height: 42px; border-radius: 12px; flex: none; display: flex;
  align-items: center; justify-content: center; font-size: 22px; }}
"""

#: Tegelkleuren (vlak, icoon) voor de toepassingen, afwisselend uit het palet.
_TILES = [
    (theme.NPULS_BLUE, theme.NPULS_YELLOW),
    (theme.NPULS_YELLOW, theme.NPULS_BLUE),
    (theme.NPULS_GREEN, theme.NPULS_PINK),
    (theme.HIGHLIGHT, "#000000"),
    (theme.NPULS_PINK, theme.NPULS_BLUE),
    (theme.NPULS_BLUE, theme.NPULS_PINK),
]


def create() -> None:
    """Registreer de route ``/``."""
    nav.register_route("/")

    @ui.page("/")
    def home_page() -> None:
        ui.add_css(_CSS)
        hero_chart.add_assets()
        with page_shell(active="/", title="Start"):
            _HomeView()


class _HomeView:
    """Beheert de startpagina: waardepropositie, intro/CTA's en de één-klik demo."""

    def __init__(self) -> None:
        self._container = ui.column().classes("w-full gap-4")
        self._step_icon: ui.icon | None = None
        self._render_intro()

    def _render_intro(self) -> None:
        self._container.clear()
        with self._container:
            self._render_hero()
            if hosting.is_hosted():
                self._render_hosted_notice()
            self._render_use_cases()

    def _render_hosted_notice(self) -> None:
        """Gehost (#350): wat er met je data gebeurt, in één oogopslag."""
        from gui.auth import current_user, is_anonymous
        from gui.components.states import info_banner

        days = hosting.get_config().retention_days
        where = (
            "Je werkruimte hoort bij deze browser; anderen kunnen er niet bij."
            if is_anonymous(current_user())
            else "Anderen kunnen niet bij je projecten."
        )
        info_banner(
            f"{where} Gebruik geen echte studentgegevens. Projecten worden na "
            f"{days} dagen zonder gebruik verwijderd."
        )

    # ── Hero ──────────────────────────────────────────────────────────────────

    def _render_hero(self) -> None:
        """Waardepropositie met de hoofdactie: de demo, of verder met je project."""
        with ui.element("section").classes("sp-hero"):
            with ui.column().classes("gap-4 items-start"):
                ui.html("<h1>Weet in februari wat september brengt</h1>")
                ui.label(
                    "Studentprognose voorspelt je instroom uit de aanmeldingen bij "
                    "Studielink. Per opleiding, en met de onzekerheid erbij."
                ).classes("text-base").style("line-height:1.6; max-width:44ch;")
                if STATE.is_initialised:
                    self._render_continue()
                else:
                    self._render_start()
            hero_chart.render()

    def _render_start(self) -> None:
        with ui.row().classes("items-center gap-3 mt-2"):
            ui.button(
                "Probeer direct met demodata", icon="play_arrow", on_click=self._run_demo
            ).props("unelevated size=16px")
            ui.button(
                "Project opzetten", on_click=lambda: ui.navigate.to("/wizard")
            ).props("flat color=black")
        ui.label("De demo gebruikt voorbeelddata en duurt ongeveer een minuut.").classes(
            "text-sm"
        )

    def _render_continue(self) -> None:
        """Er staat al een project open: ga verder, of begin bewust opnieuw."""
        name = os.path.basename(STATE.project_dir or "") or "Naamloos project"
        route, label = (
            ("/output", "Bekijk resultaten") if STATE.has_output else ("/config", "Ga verder")
        )
        with ui.row().classes("items-center gap-3 mt-2"):
            ui.button(
                label, icon="arrow_forward", on_click=lambda: ui.navigate.to(route)
            ).props("unelevated size=16px")
            ui.button("Opnieuw beginnen", on_click=self._warn_project_active).props(
                "flat color=black"
            )
        ui.label(
            "De demo staat open." if STATE.is_demo else f"Project {name} staat open."
        ).classes("text-sm")

    # ── Toepassingen ──────────────────────────────────────────────────────────

    def _render_use_cases(self) -> None:
        """Render de toepassingen als klikbare kaarten met een uitgewerkt voorbeeld."""
        with ui.row().classes("w-full items-baseline justify-between mt-6"):
            ui.label("Wat kun je ermee?").classes("text-2xl font-bold").style(
                "letter-spacing:-.02em"
            )
            ui.button(
                "Hoe werkt het model?",
                icon="schema",
                on_click=lambda: ui.navigate.to("/methodologie"),
            ).props("flat dense")
        with ui.element("div").classes("sp-uses"):
            for (icon, title, desc), (bg, fg) in zip(_USE_CASES, _TILES):
                card = ui.element("button").classes("sp-use").props("type=button")
                card.on("click", lambda i=icon, t=title: self._open_use_case(i, t))
                with card:
                    with ui.element("div").classes("sp-tile").style(
                        f"background:{bg}; color:{fg}"
                    ):
                        ui.icon(icon)
                    with ui.column().classes("gap-1"):
                        ui.label(title).classes("font-semibold")
                        ui.label(desc).classes("text-sm").style(
                            f"color:{theme.MUTED}; line-height:1.5"
                        )

    # ── Use-case detail dialogen ──────────────────────────────────────────────

    _UC_SCENARIOS: dict[str, str] = {
        "account_balance": "400 eerstejaars HBO Informatica · week 8",
        "groups":          "400 eerstejaars HBO Informatica · week 8",
        "lock":            "350 plaatsen Geneeskunde · omzettingsfactor 67%",
        "trending_down":   "Opleiding Communicatie · instroom 2020–2025",
        "fact_check":      "NVAO-visitatie HBO Informatica · 2025",
        "leaderboard":     "HBO Informatica · instroom 2021–2025 · 5 vergelijkbare instellingen",
    }

    def _open_use_case(self, icon_key: str, title: str) -> None:
        """Maak een dialoogvenster met uitgewerkt voorbeeld voor de gegeven use case."""
        render_fns = {
            "account_balance": self._uc_begroting,
            "groups": self._uc_personeel_werving,
            "lock": self._uc_numerus,
            "trending_down": self._uc_early_warning,
            "fact_check": self._uc_accreditatie,
            "leaderboard": self._uc_benchmark,
        }
        render_fn = render_fns.get(icon_key)
        if not render_fn:
            return

        scenario = self._UC_SCENARIOS.get(icon_key, "Voorbeeld-scenario")

        with ui.dialog() as dialog, ui.card().style(
            "width:560px;max-width:96vw;border-radius:16px;"
            "overflow:hidden;padding:0;"
        ):
            # Header
            with ui.row().classes(
                "w-full items-center justify-between px-5 pt-4 pb-3"
            ).style("border-bottom:1px solid #f0f0f0;"):
                with ui.row().classes("items-center gap-2 no-wrap"):
                    with ui.element("div").style(
                        f"width:32px;height:32px;border-radius:8px;"
                        f"background:{theme.ACCENT}15;display:flex;"
                        "align-items:center;justify-content:center;"
                    ):
                        ui.icon(icon_key).classes("text-lg").style(
                            f"color:{theme.ACCENT}"
                        )
                    ui.label(title).classes("font-semibold text-base")
                ui.button(icon="close", on_click=dialog.close).props(
                    "flat round dense color=grey-6"
                )
            # Scenario-badge
            with ui.element("div").classes("px-5 pt-3"):
                ui.html(
                    f'<span style="display:inline-flex;align-items:center;gap:5px;'
                    f'padding:3px 10px;border-radius:20px;font-size:11px;font-weight:500;'
                    f'background:{theme.ACCENT}12;color:{theme.ACCENT};'
                    f'border:1px solid {theme.ACCENT}30;">'
                    f"Voorbeeld · {scenario}"
                    f"</span>"
                )
            # Content
            with ui.column().classes("w-full px-5 pt-3 pb-5 gap-2").style(
                "overflow-y:auto;max-height:75vh;"
            ):
                render_fn()

        dialog.open()

    def _uc_section(self, label: str) -> None:
        ui.label(label).classes("text-xs font-semibold uppercase mt-1 mb-1").style(
            "color:#aaa;letter-spacing:0.06em;"
        )

    def _uc_comparison(self, without: str, with_forecast: str) -> None:
        """Met/zonder-prognose vergelijking — gedeeld patroon voor alle dialogen."""
        ui.separator().classes("my-2 opacity-20")
        with ui.row().classes("w-full gap-2"):
            with ui.element("div").style(
                "flex:1;padding:10px 12px;border-radius:8px;"
                "background:#f7f7f7;border:1px solid #ebebeb;"
            ):
                ui.label("Zonder prognose").classes(
                    "text-xs font-semibold mb-1"
                ).style("color:#bbb;")
                ui.label(without).classes("text-xs leading-relaxed").style(
                    "color:#999;"
                )
            with ui.element("div").style(
                f"flex:1;padding:10px 12px;border-radius:8px;"
                f"background:{theme.ACCENT}0a;border:1px solid {theme.ACCENT}25;"
            ):
                ui.label("Met prognose").classes(
                    "text-xs font-semibold mb-1"
                ).style(f"color:{theme.ACCENT};")
                ui.label(with_forecast).classes(
                    "text-xs leading-relaxed"
                ).style("color:#555;")

    def _uc_begroting(self) -> None:
        A = theme.ACCENT
        ui.label(
            "Stel: je begroot op vorig jaar (362 studenten) en er komen er 400. "
            "Dat is €419.880 rijksbijdrage die je niet had ingepland — te laat om bij te sturen. "
            "Met de prognose weet je dit in februari, ruim vóór de deadline in maart."
        ).classes("text-xs opacity-60 leading-relaxed mb-1")

        self._uc_section("Financieel effect (400 eerstejaars)")
        ui.html(f"""
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-bottom:14px;">
          <div style="background:#f9f9f9;border-radius:8px;padding:10px 12px;border:1px solid #efefef;">
            <div style="font-size:10px;color:#bbb;margin-bottom:2px;">Collegegeld</div>
            <div style="font-size:15px;font-weight:700;color:#1a1a1a;">€925.600</div>
            <div style="font-size:10px;color:#ccc;">400 × €2.314</div>
          </div>
          <div style="background:#f9f9f9;border-radius:8px;padding:10px 12px;border:1px solid #efefef;">
            <div style="font-size:10px;color:#bbb;margin-bottom:2px;">Rijksbijdrage</div>
            <div style="font-size:15px;font-weight:700;color:#1a1a1a;">€3.592.000</div>
            <div style="font-size:10px;color:#ccc;">400 × €8.980</div>
          </div>
          <div style="background:{A}0d;border-radius:8px;padding:10px 12px;border:1px solid {A}30;">
            <div style="font-size:10px;color:{A};margin-bottom:2px;font-weight:500;">Verwacht totaal</div>
            <div style="font-size:15px;font-weight:700;color:{A};">€4.517.600</div>
            <div style="font-size:10px;color:{A}99;">+€419.880 vs. vorig jaar</div>
          </div>
        </div>
        """)

        self._uc_section("Actietimeline")
        ui.html(f"""
        <div style="display:flex;align-items:center;margin-bottom:10px;">
          <div style="text-align:center;min-width:90px;">
            <div style="width:30px;height:30px;border-radius:50%;background:{A};color:#fff;
                 display:flex;align-items:center;justify-content:center;font-weight:700;
                 margin:0 auto 4px;font-size:10px;">feb</div>
            <div style="font-size:11px;color:#333;font-weight:500;">Prognose</div>
            <div style="font-size:10px;color:#aaa;">week 8</div>
          </div>
          <div style="flex:1;height:2px;background:{A}33;margin-bottom:18px;"></div>
          <div style="text-align:center;min-width:90px;">
            <div style="width:30px;height:30px;border-radius:50%;background:{A}cc;color:#fff;
                 display:flex;align-items:center;justify-content:center;font-weight:700;
                 margin:0 auto 4px;font-size:10px;">mrt</div>
            <div style="font-size:11px;color:#333;font-weight:500;">Bijstelling</div>
            <div style="font-size:10px;color:#aaa;">begroting</div>
          </div>
          <div style="flex:1;height:2px;background:{A}33;margin-bottom:18px;"></div>
          <div style="text-align:center;min-width:90px;">
            <div style="width:30px;height:30px;border-radius:50%;background:#00AF81;color:#fff;
                 display:flex;align-items:center;justify-content:center;font-weight:700;
                 margin:0 auto 4px;font-size:10px;">sep</div>
            <div style="font-size:11px;color:#333;font-weight:500;">Instroom</div>
            <div style="font-size:10px;color:#aaa;">bevestigd ✓</div>
          </div>
        </div>
        """)

        self._uc_comparison(
            "Begroting op 362 (vorig jaar). In september tekort ontdekken → noodbudget aanvragen.",
            "Prognose in februari → bijstelling in maart → optimale ruimte voor extra FTE en materiaal.",
        )

    def _uc_personeel_werving(self) -> None:
        A = theme.ACCENT
        NEG = theme.NEGATIVE
        WARN = "#E07040"
        POS = "#00AF81"
        ui.label(
            "Week 8: de prognose voorspelt 400 eerstejaars Informatica. "
            "Twee vragen moeten nu beantwoord worden: heb je genoeg docenten? "
            "En staan er ook genoeg studenten op te komen?"
        ).classes("text-xs opacity-60 leading-relaxed mb-1")

        self._uc_section("Docentbezetting (400 eerstejaars)")
        ui.html(f"""
        <div style="background:#fafafa;border:1px solid #efefef;border-radius:10px;
             padding:14px 16px;margin-bottom:12px;">
          <div style="display:grid;grid-template-columns:1fr auto 1fr auto 1fr;
               gap:6px;align-items:center;text-align:center;margin-bottom:12px;">
            <div>
              <div style="font-size:26px;font-weight:800;color:#1a1a1a;">400</div>
              <div style="font-size:10px;color:#aaa;">studenten</div>
            </div>
            <div style="font-size:20px;color:#ccc;padding:0 4px;">÷</div>
            <div>
              <div style="font-size:26px;font-weight:800;color:#1a1a1a;">25</div>
              <div style="font-size:10px;color:#aaa;">studenten/FTE</div>
            </div>
            <div style="font-size:20px;color:#ccc;padding:0 4px;">=</div>
            <div style="background:{A}0d;border-radius:8px;padding:8px 4px;">
              <div style="font-size:26px;font-weight:800;color:{A};">16</div>
              <div style="font-size:10px;color:{A}99;">FTE nodig</div>
            </div>
          </div>
          <div style="border-top:1px solid #efefef;padding-top:10px;
               display:flex;flex-direction:column;gap:4px;">
            <div style="display:flex;justify-content:space-between;font-size:12px;">
              <span style="color:#555;">Huidige bezetting</span>
              <span style="font-weight:700;color:#1a1a1a;">14 FTE</span>
            </div>
            <div style="display:flex;justify-content:space-between;font-size:12px;">
              <span style="color:#555;">Tekort</span>
              <span style="font-weight:700;color:{NEG};">−2 FTE</span>
            </div>
            <div style="margin-top:6px;padding:7px 10px;border-radius:6px;
                 background:{NEG}0d;border:1px solid {NEG}30;font-size:11px;color:{NEG};">
              Actie: 2 gastdocenten of tijdelijke contracten werven vóór april
            </div>
          </div>
        </div>
        """)

        self._uc_section("Wervingssignaal (week 8 — aanmeldingen HBO Informatica)")
        ui.html(f"""
        <div style="background:#fafafa;border:1px solid #efefef;border-radius:10px;
             padding:14px 16px;margin-bottom:12px;">
          <div style="display:flex;flex-direction:column;gap:10px;">
            <div>
              <div style="display:flex;justify-content:space-between;font-size:11px;
                   color:#999;margin-bottom:4px;">
                <span>Huidig: <strong style="color:#333;">312</strong></span>
                <span>Target: <strong style="color:#333;">400</strong></span>
              </div>
              <div style="background:#efefef;border-radius:4px;height:10px;overflow:hidden;">
                <div style="width:78%;height:100%;background:{A};border-radius:4px;"></div>
              </div>
              <div style="font-size:10px;color:#aaa;margin-top:2px;">78% van target · tekort: −88</div>
            </div>
            <div>
              <div style="font-size:11px;color:#999;margin-bottom:4px;">
                Prognose <em>zonder</em> actie: <strong style="color:{WARN};">342</strong>
                &nbsp;(tekort: −58)
              </div>
              <div style="background:#efefef;border-radius:4px;height:10px;overflow:hidden;">
                <div style="width:85.5%;height:100%;background:{WARN};border-radius:4px;opacity:0.7;"></div>
              </div>
            </div>
            <div>
              <div style="font-size:11px;color:#999;margin-bottom:4px;">
                Prognose <em>met</em> campagne: <strong style="color:{POS};">387</strong>
                &nbsp;(97% van target)
              </div>
              <div style="background:#efefef;border-radius:4px;height:10px;overflow:hidden;">
                <div style="width:96.75%;height:100%;background:{POS};border-radius:4px;"></div>
              </div>
            </div>
          </div>
        </div>
        """)

        self._uc_comparison(
            "Docenttekort pas zichtbaar in augustus; aanmeldingstekort pas in mei — beide te laat voor actie.",
            "Prognose in week 8: docenten geworven in april, campagne gestart in week 9 → geen noodscenario's.",
        )

    def _uc_numerus(self) -> None:
        A = theme.ACCENT
        POS = theme.POSITIVE
        ui.label(
            "Bij numerus fixus moet de selectiegrens juridisch houdbaar zijn. "
            "Dat vereist een data-gedreven omzettingspercentage."
        ).classes("text-xs opacity-60 leading-relaxed mb-1")

        self._uc_section("Berekening selectiegrens")
        ui.html(f"""
        <div style="background:#fafafa;border:1px solid #efefef;border-radius:10px;
             padding:14px 16px;margin-bottom:14px;">
          <div style="display:flex;flex-direction:column;gap:7px;">
            <div style="display:flex;align-items:center;justify-content:space-between;">
              <span style="font-size:12px;color:#555;">Aanmeldingen t/m week 10</span>
              <span style="font-size:13px;font-weight:700;color:#1a1a1a;">520</span>
            </div>
            <div style="display:flex;align-items:center;justify-content:space-between;">
              <span style="font-size:12px;color:#555;">Historisch omzettingspercentage</span>
              <span style="font-size:13px;font-weight:700;color:#1a1a1a;">67%</span>
            </div>
            <div style="display:flex;align-items:center;justify-content:space-between;">
              <span style="font-size:12px;color:#555;">Capaciteit opleiding</span>
              <span style="font-size:13px;font-weight:700;color:#1a1a1a;">350 plaatsen</span>
            </div>
            <div style="border-top:1px dashed #e8e8e8;padding-top:8px;
                 display:flex;align-items:center;justify-content:space-between;">
              <span style="font-size:12px;color:#333;font-weight:500;">Verwachte instroom (520 × 0.67)</span>
              <span style="font-size:15px;font-weight:800;color:{POS};">348 ✓</span>
            </div>
            <div style="font-size:11px;color:#aaa;font-style:italic;margin-top:-4px;">
              Prognose valt nét binnen capaciteit — beslissing met marge
            </div>
          </div>
          <div style="margin-top:12px;padding:10px 12px;border-radius:8px;
               background:{A}0a;border:1px solid {A}25;">
            <div style="font-size:12px;color:{A};font-weight:600;margin-bottom:3px;">
              Advies: selectiegrens op 523 aanmeldingen
            </div>
            <div style="font-size:11px;color:#666;">
              523 × 0.67 = 350 — precies de capaciteitsgrens
            </div>
          </div>
        </div>
        """)

        self._uc_comparison(
            "Onduidelijke grens → te vroeg/laat selecteren → bezwaren en rechtszaken van afgewezen kandidaten.",
            "Data-gedreven grens (523) → juridisch houdbaar → actief doorverwijzen bij overschrijding.",
        )



    def _uc_early_warning(self) -> None:
        A = theme.ACCENT
        NEG = theme.NEGATIVE
        data = [(2020, 312), (2021, 298), (2022, 271), (2023, 244), (2024, 218), (2025, 191)]
        ui.label(
            "Communicatie daalt al 5 jaar op rij. Zonder prognose-monitoring zie je "
            "dat pas als de schade al gedaan is. Met de tool signaleert het systeem "
            "de dalende trend automatisch — en geeft de instelling 2 jaar de tijd om te handelen."
        ).classes("text-xs opacity-60 leading-relaxed mb-1")

        self._uc_section("Instroom Communicatie — dalende trend")
        peak = 312
        bars_html = ""
        for year, val in data:
            pct = round(val / peak * 100)
            is_forecast = year == 2025
            is_signal = year == 2023
            bar_col = f"{NEG}55" if is_forecast else NEG
            label_col = "#aaa" if is_forecast else "#555"
            suffix = " (prognose)" if is_forecast else ""
            signal_badge = (
                f'<span style="display:inline-flex;align-items:center;gap:3px;'
                f'padding:1px 7px;border-radius:10px;font-size:9px;font-weight:600;'
                f'background:{A}15;color:{A};border:1px solid {A}30;margin-left:4px;">'
                f'⚠ prognose-signaal</span>'
            ) if is_signal else ""
            bars_html += f"""
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:5px;">
              <span style="width:32px;font-size:10px;color:#aaa;text-align:right;">{year}</span>
              <div style="flex:1;background:#efefef;border-radius:3px;height:16px;overflow:hidden;">
                <div style="width:{pct}%;height:100%;background:{bar_col};border-radius:3px;"></div>
              </div>
              <span style="width:auto;font-size:10px;color:{label_col};white-space:nowrap;">{val}{suffix}{signal_badge}</span>
            </div>"""

        ui.html(f"""
        <div style="background:#fafafa;border:1px solid #efefef;border-radius:10px;
             padding:14px 16px;margin-bottom:14px;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
            <span style="font-size:12px;font-weight:600;color:#1a1a1a;">Instroom per jaar</span>
            <span style="font-size:10px;padding:2px 8px;border-radius:10px;
                   background:{NEG}12;color:{NEG};border:1px solid {NEG}30;">−8%/jaar</span>
          </div>
          {bars_html}
        </div>
        """)

        self._uc_section("Wanneer zichtbaar?")
        ui.html(f"""
        <div style="display:flex;gap:8px;margin-bottom:6px;">
          <div style="flex:1;padding:10px 12px;border-radius:8px;
               background:{A}0a;border:1px solid {A}25;">
            <div style="font-size:11px;font-weight:600;color:{A};margin-bottom:3px;">Met prognose</div>
            <div style="font-size:11px;color:#555;line-height:1.6;">
              Trend zichtbaar in <strong>2023</strong><br>
              → 2 jaar eerder<br>
              → Nog tijd voor interventie
            </div>
          </div>
          <div style="flex:1;padding:10px 12px;border-radius:8px;
               background:#f7f7f7;border:1px solid #ebebeb;">
            <div style="font-size:11px;font-weight:600;color:#bbb;margin-bottom:3px;">Zonder prognose</div>
            <div style="font-size:11px;color:#aaa;line-height:1.6;">
              Crisis pas merkbaar in <strong>2025</strong><br>
              → Te weinig studenten<br>
              → Opleiding niet-rendabel
            </div>
          </div>
        </div>
        """)

        self._uc_section("Mogelijke interventies (2023–2024)")
        ui.html(f"""
        <div style="display:flex;flex-direction:column;gap:5px;margin-bottom:6px;">
          <div style="display:flex;align-items:center;gap:8px;font-size:11px;color:#555;">
            <span style="color:{A};font-size:14px;">•</span>
            Samenvoegen met verwante opleiding (bijv. Journalistiek)
          </div>
          <div style="display:flex;align-items:center;gap:8px;font-size:11px;color:#555;">
            <span style="color:{A};font-size:14px;">•</span>
            Vernieuwd curriculum + herpositionering in arbeidsmarkt
          </div>
          <div style="display:flex;align-items:center;gap:8px;font-size:11px;color:#555;">
            <span style="color:{A};font-size:14px;">•</span>
            Gerichte wervingscampagne op ondervertegenwoordigde regio's
          </div>
        </div>
        """)

        self._uc_comparison(
            "Daling pas merkbaar als instroom al kritiek laag is → noodscenario, mogelijk sluiting.",
            "Dalende trend 2 jaar eerder zichtbaar → tijdig interventie → opleiding behoudt levensvatbaarheid.",
        )


    def _uc_accreditatie(self) -> None:
        A = theme.ACCENT
        POS = theme.POSITIVE
        ui.label(
            "NVAO-visitaties vereisen kwantitatieve onderbouwing van strategische keuzes. "
            "Een instroom-prognose maakt groei- en stabilisatiescenario's aantoonbaar."
        ).classes("text-xs opacity-60 leading-relaxed mb-1")

        self._uc_section("Wat verwacht NVAO?")
        ui.html(f"""
        <div style="background:#fafafa;border:1px solid #efefef;border-radius:10px;
             padding:14px 16px;margin-bottom:14px;">
          <div style="display:flex;flex-direction:column;gap:8px;">
            <div style="display:flex;gap:10px;align-items:flex-start;">
              <span style="font-size:16px;color:{POS};flex-shrink:0;line-height:1.2;">✓</span>
              <div style="font-size:11px;color:#555;line-height:1.5;">
                <strong>Standaard 1 – Beoogde leerresultaten:</strong> aantonen dat de
                opleiding voldoende draagvlak heeft op basis van verwachte instroom
              </div>
            </div>
            <div style="display:flex;gap:10px;align-items:flex-start;">
              <span style="font-size:16px;color:{POS};flex-shrink:0;line-height:1.2;">✓</span>
              <div style="font-size:11px;color:#555;line-height:1.5;">
                <strong>Standaard 3 – Toetsing:</strong> stabiele cohortgrootte onderbouwen
                voor betrouwbare normering en ijking
              </div>
            </div>
            <div style="display:flex;gap:10px;align-items:flex-start;">
              <span style="font-size:16px;color:{POS};flex-shrink:0;line-height:1.2;">✓</span>
              <div style="font-size:11px;color:#555;line-height:1.5;">
                <strong>Jaarverslag / Strategisch plan:</strong> groeiprognose als
                kwantitatief bewijs bij nieuw programma of uitbreiding
              </div>
            </div>
          </div>
        </div>
        """)

        self._uc_section("Wat staat er nu in het dossier?")
        ui.html(f"""
        <div style="display:flex;gap:8px;margin-bottom:8px;">
          <div style="flex:1;padding:12px 14px;border-radius:10px;
               background:#f7f7f7;border:1px solid #ebebeb;">
            <div style="font-size:11px;font-weight:600;color:#bbb;margin-bottom:6px;">
              Zonder prognose
            </div>
            <div style="display:flex;flex-direction:column;gap:5px;">
              <div style="font-size:11px;color:#aaa;">✓ Historische instroom</div>
              <div style="font-size:11px;color:#aaa;">✓ Rendementen vorige cohorten</div>
              <div style="font-size:11px;color:#d0d0d0;">✗ Toekomstverwachting</div>
              <div style="font-size:11px;color:#d0d0d0;">✗ Meerjarentrend + bandbreedte</div>
            </div>
            <div style="margin-top:8px;font-size:10px;font-style:italic;color:#ccc;">
              Commissie vraagt: "Hoe gaat dit zich ontwikkelen?"
            </div>
          </div>
          <div style="flex:1;padding:12px 14px;border-radius:10px;
               background:{POS}08;border:1px solid {POS}30;">
            <div style="font-size:11px;font-weight:600;margin-bottom:6px;"
                 style="color:{POS};">
              <span style="color:{POS};">Met prognose</span>
            </div>
            <div style="display:flex;flex-direction:column;gap:5px;">
              <div style="font-size:11px;color:#555;">✓ Historische instroom</div>
              <div style="font-size:11px;color:#555;">✓ Rendementen vorige cohorten</div>
              <div style="font-size:11px;color:{POS};font-weight:500;">✓ Toekomstverwachting (kwantitatief)</div>
              <div style="font-size:11px;color:{POS};font-weight:500;">✓ Meerjarentrend + bandbreedte</div>
            </div>
            <div style="margin-top:8px;padding:5px 8px;border-radius:6px;
                 background:{POS}12;font-size:10px;color:{POS};font-weight:600;">
              Dossier volledig → NVAO-oordeel: Goed
            </div>
          </div>
        </div>
        """)

        self._uc_section("Kerncijfers")
        ui.html(f"""
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-bottom:6px;">
          <div style="background:#f9f9f9;border-radius:8px;padding:10px 12px;border:1px solid #efefef;">
            <div style="font-size:10px;color:#bbb;margin-bottom:2px;">Historische instroom</div>
            <div style="font-size:15px;font-weight:700;color:#1a1a1a;">362 → 400</div>
            <div style="font-size:10px;color:#ccc;">2024 → 2025 (prognose)</div>
          </div>
          <div style="background:#f9f9f9;border-radius:8px;padding:10px 12px;border:1px solid #efefef;">
            <div style="font-size:10px;color:#bbb;margin-bottom:2px;">5-jaar trend</div>
            <div style="font-size:15px;font-weight:700;color:#1a1a1a;">+9% / jaar</div>
            <div style="font-size:10px;color:#ccc;">structureel, niet conjunctureel</div>
          </div>
          <div style="background:{A}0d;border-radius:8px;padding:10px 12px;border:1px solid {A}30;">
            <div style="font-size:10px;color:{A};margin-bottom:2px;font-weight:500;">NVAO-oordeel</div>
            <div style="font-size:15px;font-weight:700;color:{A};">Goed</div>
            <div style="font-size:10px;color:{A}99;">stabiel draagvlak aangetoond</div>
          </div>
        </div>
        """)

        self._uc_comparison(
            "Groei onderbouwen met alleen historische cijfers → visitatiecommissie vraagt naar toekomstverwachting.",
            "Prognose + trendanalyse als bijlage → commissie ziet kwantitatief bewijs → sterker dossier.",
        )

    def _uc_benchmark(self) -> None:
        A = theme.ACCENT
        POS = theme.POSITIVE
        NEG = theme.NEGATIVE
        ui.label(
            "Groeit jouw instelling sneller of langzamer dan vergelijkbare instellingen? "
            "Door je eigen prognose naast die van peers te leggen zie je waar je staat "
            "en wat realistisch is om van te leren."
        ).classes("text-xs opacity-60 leading-relaxed mb-1")

        self._uc_section("HBO Informatica — instroom 2021–2025")
        # Fictieve benchmark met geanonimiseerde peers: verzonnen cijfers horen
        # niet bij de naam van een echte instelling.
        bench_data = [
            ("Jouw instelling", 245, 278, 312, 356, 400, True),
            ("Hogeschool A",    220, 241, 259, 271, 280, False),
            ("Hogeschool B",    330, 352, 378, 404, 430, False),
            ("Hogeschool C",    180, 188, 195, 204, 210, False),
            ("Hogeschool D",    260, 272, 284, 301, 318, False),
        ]
        years = [2021, 2022, 2023, 2024, 2025]
        peak = max(max(vals) for _, *vals, _ in bench_data)
        rows_html = ""
        for inst, *vals, is_own in bench_data:
            last = vals[-1]
            growth = round((vals[-1] / vals[0] - 1) * 100)
            growth_str = f"+{growth}%" if growth >= 0 else f"{growth}%"
            growth_col = POS if growth >= 10 else (NEG if growth < 0 else "#888")
            bar_bg = A if is_own else "#c8c8c8"
            font_w = "700" if is_own else "400"
            name_col = "#1a1a1a" if is_own else "#555"
            own_badge = (
                f'<span style="font-size:9px;padding:1px 6px;border-radius:8px;'
                f'background:{A}18;color:{A};border:1px solid {A}30;'
                f'margin-left:5px;font-weight:600;">jij</span>'
            ) if is_own else ""
            bar_pct = round(last / peak * 100)
            rows_html += f"""
            <div style="margin-bottom:9px;">
              <div style="display:flex;justify-content:space-between;
                   align-items:center;margin-bottom:3px;">
                <span style="font-size:11px;color:{name_col};font-weight:{font_w};">
                  {inst}{own_badge}
                </span>
                <span style="font-size:11px;font-weight:600;color:{growth_col};">
                  {growth_str}
                </span>
              </div>
              <div style="background:#efefef;border-radius:4px;height:10px;overflow:hidden;">
                <div style="width:{bar_pct}%;height:100%;background:{bar_bg};
                     border-radius:4px;{'opacity:0.5;' if not is_own else ''}"></div>
              </div>
              <div style="display:flex;justify-content:space-between;
                   font-size:9px;color:#bbb;margin-top:2px;">
                {'  '.join(f'<span>{v}</span>' for v in vals)}
              </div>
            </div>"""

        ui.html(f"""
        <div style="background:#fafafa;border:1px solid #efefef;border-radius:10px;
             padding:14px 16px;margin-bottom:12px;">
          <div style="display:flex;justify-content:space-between;align-items:center;
               margin-bottom:12px;">
            <span style="font-size:12px;font-weight:600;color:#1a1a1a;">
              Instroom eerstejaars
            </span>
            <div style="display:flex;gap:12px;">
              {'  '.join(f'<span style="font-size:10px;color:#aaa;">{y}</span>' for y in years)}
            </div>
          </div>
          {rows_html}
        </div>
        """)

        self._uc_section("Wat zie je?")
        ui.html(f"""
        <div style="display:flex;flex-direction:column;gap:6px;margin-bottom:10px;">
          <div style="display:flex;gap:10px;align-items:flex-start;padding:9px 12px;
               border-radius:8px;background:{A}08;border:1px solid {A}20;">
            <span style="font-size:14px;flex-shrink:0;">📈</span>
            <div style="font-size:11px;color:#444;line-height:1.55;">
              <strong>Jij groeit het snelst (+63%)</strong> — maar Hogeschool B heeft meer absolute volume.
              Schaalvoordelen zijn daar mogelijk groter.
            </div>
          </div>
          <div style="display:flex;gap:10px;align-items:flex-start;padding:9px 12px;
               border-radius:8px;background:#f7f7f7;border:1px solid #e8e8e8;">
            <span style="font-size:14px;flex-shrink:0;">💡</span>
            <div style="font-size:11px;color:#555;line-height:1.55;">
              Hogeschool D groeit stabiel (+22%) zonder grote pieken — mogelijk een
              stabieler aanmeldpatroon om van te leren voor prognose-nauwkeurigheid.
            </div>
          </div>
          <div style="display:flex;gap:10px;align-items:flex-start;padding:9px 12px;
               border-radius:8px;background:#f7f7f7;border:1px solid #e8e8e8;">
            <span style="font-size:14px;flex-shrink:0;">⚠️</span>
            <div style="font-size:11px;color:#555;line-height:1.55;">
              Hogeschool A en C groeien nauwelijks — vergelijkbare regio, andere uitkomst.
              Aanleiding voor strategisch gesprek.
            </div>
          </div>
        </div>
        """)

        self._uc_comparison(
            "Jouw groei ziet er sterk uit — maar je weet niet of je achterloopt of voorloopt op peers.",
            "Benchmarkprognose toont: jij groeit het snelst. Leer van stabiele peers voor betere voorspelkwaliteit.",
        )

    # ── CTA (start / al-actief) ───────────────────────────────────────────────

    def _warn_project_active(self) -> None:
        """Vraag bevestiging: er kan één project tegelijk open zijn."""
        with ui.dialog() as dialog, ui.card().classes("w-[28rem] max-w-full"):
            ui.label("Opnieuw beginnen?").classes("text-lg font-semibold")
            ui.label(
                "Er kan één project tegelijk open zijn. Je huidige project wordt "
                "gesloten, niet verwijderd. Daarna kun je de demo starten of een nieuw "
                "project opzetten."
            ).classes("text-sm")

            def _reset() -> None:
                STATE.project_dir = None
                STATE.config_saved = False
                dialog.close()
                ui.navigate.to("/")

            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Annuleren", on_click=dialog.close).props("flat")
                ui.button("Project sluiten", on_click=_reset).props("unelevated")
        dialog.open()

    # ── Demo-uitvoering ───────────────────────────────────────────────────────

    async def _run_demo(self) -> None:
        """Voer init → demodata → pipeline automatisch uit in een tijdelijke map."""
        if hosting.is_hosted():
            # Gehost (#350): in de eigen opslagplek, zodat de demo als gewoon
            # project terug te vinden is en onder de bewaartermijn valt.
            project_dir = hosting.new_project_dir(STATE.root, create=True)
        else:
            project_dir = tempfile.mkdtemp(prefix="sp-demo-")
        STATE.project_dir = project_dir
        self._step_icon = None

        self._container.clear()
        with self._container:
            with ui.card().classes("w-full"):
                with ui.row().classes("items-center gap-3 no-wrap mb-3"):
                    with ui.element("div").style(
                        f"width:44px;height:44px;border-radius:10px;"
                        f"background:{theme.ACCENT}1a;"
                        "display:flex;align-items:center;justify-content:center;flex-shrink:0"
                    ):
                        ui.icon("rocket_launch").classes("text-2xl").style(
                            f"color:{theme.ACCENT}"
                        )
                    with ui.column().classes("gap-0"):
                        ui.label("Demo wordt uitgevoerd").classes(
                            "text-lg font-semibold"
                        )
                        ui.label(
                            os.path.basename(project_dir)
                            if hosting.is_hosted()
                            else project_dir
                        ).classes("text-xs font-mono opacity-50")

                ui.separator().classes("my-1")

                self._steps = ui.column().classes("w-full gap-2 my-2")
                self._progress = ui.linear_progress(value=0.0, show_value=False)
                self._progress.set_visibility(False)
                self._pipeline_progress = ProgressCard()

                panel = ProcessPanel()

                self._error = ui.column().classes("w-full")

        try:
            self._step("Projectmap aanmaken…")
            if await panel.run(["init"], cwd=project_dir) != 0:
                return

            filtering_io.save_filtering(
                os.path.join(project_dir, "configuration", "filtering", "base.json"),
                _DEMO_FILTERING,
            )

            self._step("Demodata downloaden…")
            try:
                await self._download_demodata(project_dir)
            except Exception as exc:  # noqa: BLE001
                self._demo_failed(
                    "De demodata kon niet worden gedownload.",
                    "Controleer je internetverbinding en probeer het opnieuw. "
                    "Je kunt ook direct een project opzetten met je eigen "
                    f"bestanden. Details: {exc}",
                )
                return

            self._step("Het seizoen voorspellen, van week 2 tot en met 22…")
            # Gehost (#350): bij drukte wacht de run in de rij; laat dat zien,
            # want de log met de status staat standaard ingeklapt.
            with self._steps:
                queue_label = ui.label("").classes("text-sm ml-9").style(
                    f"color:{theme.WARNING_TEXT}"
                )
            queue_label.set_visibility(False)

            def _on_queue(position: int) -> None:
                queue_label.set_text(
                    f"Het is druk: je staat in de wachtrij op plek {position}. "
                    "De demo start vanzelf; laat deze pagina open."
                )
                queue_label.set_visibility(True)

            def _on_line(line: str) -> None:
                queue_label.set_visibility(False)
                self._pipeline_progress.on_line(line)

            self._pipeline_progress.start()
            rc = await panel.run(
                # --dashboard: de interactieve dashboards horen bij de eerste
                # indruk en zijn via Resultaten direct te openen (#322).
                [
                    "-d", "cwf",
                    "-w", *(str(w) for w in DEMO_WEEKS),
                    "-y", DEMO_YEAR,
                    "--yes",
                    "--dashboard",
                ],
                cwd=project_dir,
                on_line=_on_line,
                on_queue=_on_queue,
            )
            queue_label.set_visibility(False)
            self._pipeline_progress.complete(success=rc == 0, stopped=panel.stopped)
        except Exception as exc:  # noqa: BLE001
            self._demo_failed("De demo kon niet worden voltooid.", f"Details: {exc}")
            return

        if rc == 0:
            self._on_demo_done()
        elif not panel.stopped:
            self._demo_failed(
                "De demo-voorspelling is niet gelukt.",
                "Open hierboven de technische log voor de details.",
            )

    def _demo_failed(self, message: str, hint: str) -> None:
        """Toon een mislukte demo en geef de gebruiker de startpagina terug.

        Het half aangemaakte demoproject wordt losgelaten, zodat de knoppen
        "Project opzetten" en "Probeer direct met demodata" weer werken (#322).
        """
        STATE.project_dir = None
        try:
            with self._error:
                error_banner(message, hint)
                ui.button(
                    "Terug naar start",
                    icon="home",
                    on_click=lambda: ui.navigate.to("/"),
                ).props("unelevated").classes("mt-2")
        except RuntimeError:
            # De gebruiker heeft de pagina al verlaten; niets meer te tonen.
            pass

    def _on_demo_done(self) -> None:
        STATE.demo_dir = STATE.project_dir  # Resultaten toont dan vervolgstappen
        self._step("Klaar!", done=True)
        with self._steps:
            ui.button(
                "Bekijk resultaten",
                icon="insights",
                on_click=lambda: ui.navigate.to("/output"),
            ).props("unelevated").classes("mt-1")
            # In een levende container: de startknop van de demo bestaat niet meer.
            ui.timer(0.8, lambda: ui.navigate.to("/output"), once=True)

    def _step(self, text: str, *, done: bool = False) -> None:
        """Voeg een stap toe; de vorige is dan klaar en krijgt een vinkje."""
        if self._step_icon is not None:
            self._step_icon.props(remove="color=primary").props("color=positive")
            self._step_icon.set_name("check_circle")
        with self._steps:
            with ui.row().classes("items-center gap-3 py-1"):
                self._step_icon = ui.icon("check_circle" if done else "pending").props(
                    f"color={'positive' if done else 'primary'}"
                ).classes("text-2xl")
                ui.label(text).classes("text-sm" + (" font-semibold" if done else ""))

    async def _download_demodata(self, project_dir: str) -> None:
        dest = os.path.join(project_dir, "data", "input_raw")
        # Echte voortgang i.p.v. een eindeloze balk: de gebruiker ziet of de
        # download vordert of vastzit.
        holder: dict = {"value": 0.0}
        self._progress.props(remove="indeterminate")
        self._progress.set_value(0.0)
        self._progress.set_visibility(True)

        def _tick() -> None:
            frac = max(holder["value"], 0.0)
            self._progress.set_value(frac)
            pct_label.set_text(f"{frac * 100:.0f}% gedownload")

        # Label én timer in een bestaande container aanmaken: de knop waarmee de
        # demo startte is na container.clear() al verwijderd, dus de huidige
        # slot-context is niet meer bruikbaar.
        with self._steps:
            pct_label = ui.label("0% gedownload").classes("text-xs opacity-60 ml-9")
            timer = ui.timer(0.2, _tick)

        def _work() -> None:
            demodata.obtain_demo_data(
                dest, progress_cb=lambda f: holder.__setitem__("value", f)
            )

        try:
            await asyncio.to_thread(_work)
        finally:
            timer.cancel()
            self._progress.set_visibility(False)
            pct_label.delete()
