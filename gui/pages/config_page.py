"""Configuratie-editor: drie tabbladen — Basis, Geavanceerd, JSON.

Basis:       instelling en einde van het academisch jaar.
Geavanceerd: CWF-model, filter, numerus fixus, uitgesloten jaren en inlezen.
JSON:        het hele configuratiebestand, voor wie dat gewend is.
"""

from __future__ import annotations

import asyncio
import glob
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager

import pandas as pd
from nicegui import ui

from gui import config_io, filtering_io, hosting, nav, theme
from gui.components.layout import page_shell
from gui.components.states import empty_state, error_banner, info_banner, section_title
from gui.data_upload import scan_data_year_bounds, selectable_exclusion_years
from gui.state import STATE
from studentprognose.data.institution_names import (
    institution_label,
    institution_options,
    load_institution_names,
)

#: Vertraging (s) waarmee een wijziging naar de auto-save wordt gedebounced, zodat
#: snel typen niet bij elke toetsaanslag valideert en naar schijf schrijft.
_AUTOSAVE_DELAY_S = 0.6


def _separator_name(sep: str) -> str:
    """Leesbare naam van een scheidingsteken voor in een kop (bijv. ``,`` → komma)."""
    return {";": "puntkomma", ",": "komma", "\t": "tab", "|": "verticale streep"}.get(
        sep, f"'{sep}'"
    )


def _institution_choice(value) -> list[str]:
    """Zet de keuze van de instellingskiezer om naar ``institution_filter``.

    De GUI laat precies één instelling kiezen; de config houdt het lijstformaat
    aan dat de CLI en pipeline verwachten.

    Args:
        value: De gekozen Brincode, of ``None``/leeg als niets gekozen is.

    Returns:
        ``[code]`` bij een keuze, anders een lege lijst.
    """
    code = str(value).strip() if value is not None else ""
    return [code] if code else []


def _load_brincodes(project_dir: str) -> list[str]:
    """Lees unieke Brincodes uit de telbestanden van het project, gesorteerd."""
    tel_dir = os.path.join(project_dir, "data", "input_raw", "telbestanden")
    codes: set[str] = set()
    for path in glob.glob(os.path.join(tel_dir, "*.csv")):
        try:
            # Alleen deze kolom lezen: bij honderden bestanden scheelt dat seconden.
            frame = pd.read_csv(path, usecols=["Brincode"], dtype=str)
        except (OSError, ValueError):  # onleesbaar, leeg of zonder Brincode
            continue
        codes.update(c.strip() for c in frame["Brincode"].dropna().unique())
    codes.discard("")
    return sorted(codes)


#: CWF-parameters die de editor als losse velden toont: (sleutel, label, min, max,
#: stap, uitleg). De overige ``cwf_params`` zijn via het JSON-tabblad te wijzigen.
_CWF_FIELDS: list[tuple[str, str, float, float | None, float, str]] = [
    ("confidence_level", "Zekerheid van de marge", 0.5, 0.99, 0.01,
     "0,95 betekent: in 95 van de 100 gevallen hoort de instroom binnen de marge te vallen."),
    ("interval_min_half_width", "Kleinste marge (studenten)", 0, 50, 1,
     "De marge is aan elke kant minstens zo groot."),
    ("pool_shrinkage_k", "Leunen op vergelijkbare opleidingen", 0, 20, 0.5,
     "Hoger: een opleiding met weinig eigen jaren leunt meer op vergelijkbare opleidingen."),
    ("mean_alpha", "Voorkeur voor recente jaren", 0, 5, 0.05,
     "Hoger: oude jaren tellen sneller minder mee."),
    ("upper_bound_cap_fill_rate", "Bovengrens beperken vanaf", 0, 1, 0.01,
     "Is dit deel van de aanmeldingen binnen, dan ligt de bovengrens nooit boven het "
     "aantal aanmelders."),
    ("reliability_orange_min_fill", "Label Oranje vanaf", 0, 1, 0.05,
     "Deel van de aanmeldingen dat binnen moet zijn. Eronder is het label altijd Rood."),
    ("reliability_green_min_fill", "Label Groen vanaf", 0, 1, 0.05,
     "Deel van de aanmeldingen dat binnen moet zijn voor Groen."),
    ("reliability_green_max_own_error", "Grootste fout bij Groen", 0, 2, 0.01,
     "Grootste fout in eerdere jaren waarbij Groen nog mag. 0,15 is ongeveer 16%."),
    ("reliability_red_min_own_error", "Label Rood boven een fout van", 0, 5, 0.05,
     "Zat het model er in een eerder jaar verder naast, dan is het label Rood."),
]

HELP = {
    "min_training_year": "Oudere collegejaren tellen niet mee.",
    "validation_separator": "Het teken tussen de kolommen in je telbestanden.",
    "validation_programme_column": (
        "Kolom met de opleiding. Meestal 'Groepeernaam'; kies 'Isatcode' als je bestand die "
        "kolom niet heeft."
    ),
    "validation_herkomst_allowed": "Een andere waarde in de kolom Herkomst geeft een melding.",
    "validation_required_columns": "Ontbreekt een van deze kolommen, dan stopt de controle.",
    "aggregate": "Nodig als je bestand meerdere rijen heeft per opleiding, week en herkomst.",
    "drop_deleted": "Slaat rijen over die in je bronsysteem als verwijderd zijn gemarkeerd.",
    "cpu_count": "Lager maakt een run langzamer, maar laat ruimte voor andere programma's.",
    "excl_year": "Collegejaar, bijvoorbeeld 2020.",
    "excl_herkomst": "Alleen voor NL, EER of Niet-EER. Mag leeg blijven.",
    "excl_examentype": "Alleen voor Bachelor, Master of Pre-master. Mag leeg blijven.",
    "excl_opleiding": "Alleen voor één opleiding (isatcode). Mag leeg blijven.",
}

_EXCL_PLACEHOLDERS = {
    "year": "2020",
    "herkomst": "NL, EER of Niet-EER",
    "examentype": "Bachelor of Master",
    "opleiding": "isatcode",
}


@contextmanager
def _section(title: str, icon: str, intro: str, *, state: str = "", opened: bool = False) -> Iterator[ui.expansion]:
    """Inklapbare kaart voor één groep instellingen.

    Args:
        title: Naam van de groep.
        icon: Icoon in de tegel.
        intro: Eén zin uitleg bovenaan.
        state: Korte stand van zaken, zichtbaar als de kaart dicht is.
        opened: Begin uitgeklapt.
    """
    with ui.card().classes("w-full").style("padding: 6px 22px"), ui.expansion(value=opened).classes(
        "w-full"
    ).props(f'header-class="px-0 py-3" aria-label="{title}"') as expansion:
        with expansion.add_slot("header"), ui.row().classes("items-center gap-4 grow no-wrap"):
            with ui.element("div").classes("sp-tile").style(
                f"background:{theme.TINT_BLUE}; color:{theme.PRIMARY}; font-size:19px"
            ):
                ui.icon(icon)
            with ui.column().classes("gap-0"):
                ui.label(title).classes("text-base font-semibold").props("role=heading aria-level=2")
                if state:
                    ui.label(state).classes("text-sm").style(f"color:{theme.MUTED}")
        with ui.column().classes("w-full gap-4 pb-4"):
            ui.label(intro).classes("text-sm").style("max-width:75ch")
            yield expansion


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def create() -> None:
    """Registreer de route ``/config``."""
    nav.register_route("/config")

    @ui.page("/config", response_timeout=60)
    async def config_page() -> None:
        with page_shell(active="/config", title="Configuratie"):
            section_title("Configuratie", "Kies je instelling. De rest mag je laten staan; wijzigingen worden vanzelf bewaard.")
            if not STATE.is_initialised:
                empty_state(
                    icon="folder_off",
                    title="Nog geen project",
                    message="Kies eerst een project voordat je de configuratie kunt bewerken.",
                    action_label="Project opzetten",
                    on_action=lambda: ui.navigate.to("/wizard"),
                )
                return
            # De telbestanden lezen kan seconden duren. In een aparte thread
            # blijft de server intussen reageren; anders verliest de browser de
            # verbinding en springt hij terug naar de vorige pagina.
            view = await asyncio.to_thread(_ConfigView, STATE.config_path)
            view.render()


class _ConfigView:
    """Drie-tabbladen configuratie-editor: Basis · Geavanceerd · JSON.

    De constructor leest alleen bestanden en maakt geen UI-elementen, zodat hij
    in een aparte thread kan draaien; :meth:`render` tekent daarna de pagina.
    """

    def __init__(self, path: str) -> None:
        self._path = path
        #: Generatieteller voor de debounced auto-save (zie :meth:`_mark_dirty`).
        self._dirty_gen = 0
        #: Melding als de configuratie niet te laden is (getoond in :meth:`render`).
        self._load_error: str | None = None
        try:
            self._config = config_io.load_config(path)
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            self._load_error = f"Controleer {os.path.basename(path)}. Details: {exc}"
            self._config = {}
            return
        self._nf_rows: list[dict] = [
            {"key": k, "value": v}
            for k, v in self._config.setdefault("numerus_fixus", {}).items()
        ]
        self._excl_rows: list[dict] = [
            dict(item) for item in self._config.setdefault("excluded_data_points", [])
        ]
        #: Kiesbare uitsluitingsjaren = overlap tussen telbestand en oktober-bestand.
        try:
            project_dir = os.path.dirname(os.path.dirname(path))
            self._selectable_years = selectable_exclusion_years(
                scan_data_year_bounds(project_dir)
            )
        except Exception:
            self._selectable_years = []
        self._filtering_data = filtering_io.load_filtering(STATE.filtering_path)
        self._filtering = self._filtering_data["filtering"]
        self._student_df = self._load_student_count_df()
        #: {isatcode_str: label} voor de opleiding-dropdowns (filter + numerus fixus).
        self._programme_options = self._build_programme_options()
        #: Instellingen in de telbestanden, voor de instellingskiezer.
        self._data_brincodes = _load_brincodes(
            os.path.dirname(os.path.dirname(path))
        )

    def render(self) -> None:
        """Teken de editor, of een foutmelding als de configuratie niet laadde."""
        if self._load_error is not None:
            error_banner("De configuratie kon niet worden geladen.", self._load_error)
            return
        self._build()

    # ─── Hoofd-layout ────────────────────────────────────────────────────────

    def _build(self) -> None:
        with ui.tabs().props("indicator-color=accent align=left").classes("w-full") as tabs:
            tab_basis = ui.tab("Basis", icon="account_balance")
            tab_adv = ui.tab("Geavanceerd", icon="tune")
            tab_json = ui.tab("JSON", icon="terminal")

        with ui.tab_panels(tabs, value=tab_basis).classes("w-full"):
            with ui.tab_panel(tab_basis).classes("gap-4"):
                self._institution_card()
                self._week_card()
            with ui.tab_panel(tab_adv).classes("gap-3"):
                self._build_advanced()
            with ui.tab_panel(tab_json).classes("gap-4"):
                self._build_json()

        with ui.row().classes("w-full justify-end"):
            ui.button(
                "Naar Uitvoeren", icon="arrow_forward", on_click=self._on_next_click
            ).props("unelevated")

    # ─── Basis-tabblad ───────────────────────────────────────────────────────

    def _institution_card(self) -> None:
        current = [str(c) for c in self._config.setdefault("institution_filter", [])]

        data_codes = self._data_brincodes
        # Zonder telbestanden: kies uit alle instellingen in de DUO-lijst.
        choice_codes = data_codes or list(load_institution_names())
        # Een code uit de config die niet in de lijst staat, blijft kiesbaar.
        options = institution_options([*current, *choice_codes])
        selected = current[0] if len(current) == 1 else None

        with ui.card().classes("w-full"), ui.row().classes("w-full items-start gap-4 no-wrap"):
            with ui.element("div").classes("sp-tile").style(
                f"background:{theme.NPULS_YELLOW}; color:{theme.PRIMARY}"
            ):
                ui.icon("account_balance")
            with ui.column().classes("gap-1 grow min-w-0"):
                ui.label("Jouw instelling").classes("text-base font-semibold").props(
                    "role=heading aria-level=2"
                )
                ui.label("De voorspelling gebruikt dan alleen de aanmeldingen van die instelling.").classes(
                    "text-sm"
                ).style(f"color:{theme.MUTED}")
                self._inst_select = (
                    ui.select(
                        options=options,
                        value=selected,
                        label="Kies je hogeschool of universiteit",
                        with_input=True,
                        clearable=True,
                    )
                    .props("outlined input-debounce=0")
                    .classes("w-full mt-2")
                )
                self._inst_select.on_value_change(self._on_institution_change)
                ui.label(
                    f"{_count(len(data_codes), 'instelling', 'instellingen')} gevonden in je telbestanden."
                    if data_codes
                    else "Er zijn nog geen telbestanden: je kiest uit alle hogescholen en universiteiten."
                ).classes("text-sm").style(f"color:{theme.MUTED}")
                if len(current) > 1:
                    names = ", ".join(institution_label(c) for c in current)
                    ui.label(
                        f"Er staan nu meerdere instellingen ingesteld ({names}). Kies er één; "
                        "tot die tijd blijft dit zo staan."
                    ).classes("text-sm font-medium")
                self._inst_empty_hint = ui.label(
                    "Nog geen instelling gekozen: alle instellingen in je telbestanden worden "
                    "bij elkaar opgeteld."
                ).classes("text-sm font-medium sp-error")
                self._inst_empty_hint.set_visibility(not current)

    def _week_card(self) -> None:
        mc = self._config.setdefault("model_config", {})
        _REC_WEEK = 38
        _PRESET_WEEKS = [36, 37, 38, 39, 40]
        _MIN_WEEK, _MAX_WEEK = 1, 52

        def _current() -> int:
            return int(mc.get("final_academic_week", _REC_WEEK))

        def _start_week(final: int) -> int:
            """Eerste week van het academisch jaar (reset-week net na ``final``)."""
            return final + 1 if final < _MAX_WEEK else 1

        def _apply(week: int) -> None:
            """Zet de eindweek, houd de UI in sync en markeer als gewijzigd."""
            week = max(_MIN_WEEK, min(_MAX_WEEK, week))
            mc["final_academic_week"] = week
            self._mark_dirty()
            _week_tiles.refresh()
            _horizon_hint.refresh()

        @ui.refreshable
        def _week_tiles() -> None:
            current = _current()
            # Een handmatig gekozen week buiten de vaste keuzes blijft zichtbaar.
            with ui.row().classes("gap-2 mt-2"):
                for week in sorted(set(_PRESET_WEEKS) | {current}):
                    ui.button(
                        f"Week {week}" + (" (aanbevolen)" if week == _REC_WEEK else ""),
                        color=None,
                        on_click=lambda w=week: _apply(w),
                    ).props(f"flat aria-pressed={'true' if week == current else 'false'}").classes(
                        "sp-seg" + (" is-on" if week == current else "")
                    )

        @ui.refreshable
        def _horizon_hint() -> None:
            current = _current()
            ui.label(
                f"Het academisch jaar loopt van week {_start_week(current)} tot en met week "
                f"{current} een jaar later."
            ).classes("text-sm").style(f"color:{theme.MUTED}")

        with ui.card().classes("w-full"), ui.row().classes("w-full items-start gap-4 no-wrap"):
            with ui.element("div").classes("sp-tile").style(
                f"background:{theme.PRIMARY}; color:{theme.NPULS_YELLOW}"
            ):
                ui.icon("calendar_month")
            with ui.column().classes("gap-1 grow min-w-0"):
                ui.label("Einde van het academisch jaar").classes("text-base font-semibold").props(
                    "role=heading aria-level=2"
                )
                ui.label("Laatste week waarin Studielink nog meetelt. Voor de meeste instellingen is dat 38.").classes(
                    "text-sm"
                ).style(f"color:{theme.MUTED}")
                _week_tiles()
                _horizon_hint()

    def _render_excl_year_chips(self) -> None:
        self._excl_years_chips.clear()
        years = config_io.excluded_years(self._excl_rows)

        if not years:
            with self._excl_years_chips:
                ui.label("Geen jaren uitgesloten.").classes("text-sm").style(f"color:{theme.MUTED}")
            return

        with self._excl_years_chips:
            for year in (str(y) for y in years):
                self._chip(year, lambda _e, y=year: self._remove_excl_year(y))

    @staticmethod
    def _chip(text: str, on_remove) -> None:
        """Gekozen waarde met een kruisje om hem weg te halen."""
        with ui.row().classes("items-center gap-1 pl-3 pr-1 py-1 rounded-full no-wrap").style(
            f"background:{theme.TINT_BLUE}"
        ):
            ui.label(text).classes("text-sm font-medium")
            ui.button(icon="close", on_click=on_remove).props(
                f'flat round dense size=sm color=dark aria-label="{text} weghalen"'
            )

    def _available_year_options(self) -> list[int]:
        """Kiesbare jaren minus de reeds uitgesloten jaren (oplopend)."""
        excluded = set(config_io.excluded_years(self._excl_rows))
        return [y for y in self._selectable_years if y not in excluded]

    def _refresh_year_input(self) -> None:
        """Werk de select-opties bij nadat de uitsluitingslijst is veranderd."""
        inp = getattr(self, "_new_year_input", None)
        if inp is None:
            return
        opts = self._available_year_options()
        inp.set_options(opts, value=(opts[0] if opts else None))

    def _add_excl_year(self) -> None:
        if self._new_year_input is None:
            return
        raw = self._new_year_input.value
        if raw is None:
            ui.notify("Kies eerst een jaar.", type="warning")
            return
        try:
            yr = int(raw)
        except (TypeError, ValueError):
            ui.notify("Ongeldig jaar.", type="warning")
            return
        if yr not in self._selectable_years:
            rng = (
                f" ({self._selectable_years[0]}–{self._selectable_years[-1]})"
                if self._selectable_years
                else ""
            )
            ui.notify(
                f"Jaar {yr} valt buiten de beschikbare data{rng}.",
                type="warning",
            )
            return
        existing = {str(r.get("year", "")) for r in self._excl_rows}
        if str(yr) in existing:
            ui.notify(f"Jaar {yr} is al uitgesloten.", type="warning")
            return
        self._excl_rows.append({"year": yr})
        self._config["excluded_data_points"] = self._excl_rows
        self._render_excl_year_chips()
        self._refresh_year_input()
        self._mark_dirty()

    def _remove_excl_year(self, yr_str: str) -> None:
        self._excl_rows = [
            r for r in self._excl_rows if str(r.get("year", "")) != yr_str
        ]
        self._config["excluded_data_points"] = self._excl_rows
        self._render_excl_year_chips()
        self._refresh_year_input()
        self._mark_dirty()

    def _add_covid_years(self) -> None:
        # Alleen COVID-jaren die de data dekt (de knop verschijnt sowieso
        # alleen dan) en nog niet uitgesloten zijn.
        existing = {str(r.get("year", "")) for r in self._excl_rows}
        added = [
            yr
            for yr in (2020, 2021)
            if yr in self._selectable_years and str(yr) not in existing
        ]
        for yr in added:
            self._excl_rows.append({"year": yr})
        if added:
            self._config["excluded_data_points"] = self._excl_rows
            self._render_excl_year_chips()
            self._refresh_year_input()
            self._mark_dirty()
            ui.notify(
                f"Uitgesloten: {', '.join(str(y) for y in added)}.",
                type="positive",
            )
        else:
            ui.notify("Deze jaren zijn al uitgesloten.", type="info")

    # ─── Geavanceerd-tabblad ─────────────────────────────────────────────────

    def _build_advanced(self) -> None:
        self._cwf_section()
        self._filtering_section()
        self._nf_section()
        self._excl_section()
        self._validation_section()
        self._runtime_section()

    def _load_student_count_df(self):
        path = os.path.join(
            STATE.project_dir, "data", "input", "student_count_first-years.xlsx"
        )
        if not os.path.isfile(path):
            return None
        try:
            return pd.read_excel(path)
        except (OSError, ValueError):
            return None

    def _programme_col(self) -> str:
        """Naam van de isatcode-/programmakolom (config-driven)."""
        return self._config.get("column_roles", {}).get("programme", "Croho groepeernaam")

    @staticmethod
    def _read_table(
        path: str, *, sep: str | None = None, columns: tuple[str, ...] | None = None
    ):
        """Lees een CSV/XLSX defensief; ``None`` bij ontbreken of leesfout.

        Voor CSV's zonder expliciete ``sep`` wordt de scheidingstekens
        automatisch bepaald: telbestanden komen zowel puntkomma-gescheiden
        (legacy Studielink) als komma-gescheiden (SQL-export) voor. We
        proberen beide en kiezen de variant die meer dan één kolom oplevert.
        Met ``columns`` (alleen samen met ``sep``) worden enkel die kolommen
        gelezen, voor zover aanwezig.
        """
        if not os.path.isfile(path):
            return None
        try:
            if path.lower().endswith((".xlsx", ".xls")):
                return pd.read_excel(path)
            if sep is not None:
                usecols = None if columns is None else (lambda c: c in columns)
                return pd.read_csv(path, sep=sep, usecols=usecols)
            best = None
            for candidate in (";", ","):
                try:
                    df = pd.read_csv(path, sep=candidate)
                except (OSError, ValueError):
                    continue
                if df.shape[1] > 1:
                    return df
                best = df if best is None else best
            return best
        except (OSError, ValueError):
            return None

    @staticmethod
    def _detect_csv_sep(path: str) -> str:
        """Bepaal ``;`` of ``,`` als scheidingsteken voor een telbestand-CSV.

        Leest alleen de kop van het bestand met elk kandidaat-scheidingsteken en
        kiest degene die de meeste kolommen oplevert. Valt terug op ``;`` (het
        legacy Studielink-formaat) als niets uitsluitsel geeft.
        """
        if not os.path.isfile(path):
            return ";"
        best_sep, best_cols = ";", 0
        for candidate in (";", ","):
            try:
                head = pd.read_csv(path, sep=candidate, nrows=1)
            except (OSError, ValueError):
                continue
            if head.shape[1] > best_cols:
                best_sep, best_cols = candidate, head.shape[1]
        return best_sep

    def _build_programme_options(self) -> dict[str, str]:
        """{isatcode_str: label} voor de opleiding-dropdowns.

        Haalt de opleidingen (isatcodes, en de naam waar bekend) uit álle
        beschikbare bronnen, zodat de dropdown al gevuld is zodra de gebruiker
        data heeft geüpload — ook vóór de eerste pipeline-run. Bronnen, in
        prioriteitsvolgorde voor de naam:

        1. het ruwe **oktober-bestand** (``Isatcode`` + ``Groepeernaam Croho``);
        2. de ruwe **telbestanden** (``Isatcode`` + ``Groepeernaam``);
        3. het bewerkte **1cijferho**-bestand (isatcode + naam);
        4. het bewerkte **student_count**-bestand (alleen isatcodes);
        5. reeds geconfigureerde sleutels (filter + numerus fixus);
        6. de officiële DUO-naam (``Dec_opleidingscode.asc``) voor codes zonder
           naam uit de bronnen hierboven,

        zodat bestaande selecties zichtbaar blijven ook als de data ze (nog) niet
        bevat.
        """
        import glob

        prog_col = self._programme_col()
        project = STATE.project_dir or ""
        input_dir = os.path.join(project, "data", "input")
        raw_dir = os.path.join(project, "data", "input_raw")
        okt_cols = self._config.get("columns", {}).get("oktober", {})

        name_map: dict[str, str] = {}
        codes: list = []

        def _harvest(df, code_col: str, name_col: str | None) -> None:
            if df is None or code_col not in df.columns:
                return
            codes.extend(df[code_col].dropna().unique().tolist())
            if name_col and name_col in df.columns:
                for key, name in filtering_io.programme_name_map(
                    df, code_col=code_col, name_col=name_col
                ).items():
                    # setdefault: eerste bron (hoogste prioriteit) wint de naam.
                    name_map.setdefault(key, name)

        # 1. Oktober-bestand — beschikbaar vóór de run, met naam.
        _harvest(
            self._read_table(os.path.join(raw_dir, "oktober_bestand.xlsx")),
            okt_cols.get("Isatcode", "Isatcode"),
            okt_cols.get("Groepeernaam Croho", "Groepeernaam Croho"),
        )
        # 2. Telbestanden — beschikbaar vóór de run; naam waar aanwezig.
        # Telbestanden komen puntkomma- (legacy Studielink) én komma-gescheiden
        # (SQL-export, o.a. de demodataset) voor. Bepaal het scheidingsteken
        # één keer uit het eerste bestand en hergebruik dat, zodat we niet elk van
        # honderden bestanden twee keer hoeven te lezen.
        tel_paths = sorted(glob.glob(os.path.join(raw_dir, "telbestanden", "*.csv")))
        tel_sep = self._detect_csv_sep(tel_paths[0]) if tel_paths else ";"
        for path in tel_paths:
            _harvest(
                self._read_table(
                    path, sep=tel_sep, columns=("Isatcode", "Groepeernaam")
                ),
                "Isatcode",
                "Groepeernaam",
            )
        # 3. 1cijferho — bewerkt, met naam.
        _harvest(
            self._read_table(
                os.path.join(input_dir, "1cijferho_student_count_first-years.csv")
            ),
            prog_col,
            "groepeernaam_croho",
        )
        # 4. student_count — bewerkt, alleen isatcodes.
        _harvest(self._student_df, prog_col, None)
        # 5. Reeds geconfigureerde sleutels.
        codes += list(self._filtering.get("programme", []))
        codes += [r.get("key") for r in self._nf_rows]
        # 6. Officiële DUO-naam (#326) voor codes die nergens anders een naam
        # hebben. Laagste prioriteit: eigen namen van de instelling gaan voor.
        name_map = filtering_io.with_duo_names(
            codes, name_map, self._programme_names_path(project)
        )

        return filtering_io.build_programme_options(codes, name_map)

    def _programme_names_path(self, project: str) -> str:
        """Pad naar een eigen DUO-tabel uit ``paths.path_programme_names`` (of ``""``)."""
        path = self._config.get("paths", {}).get("path_programme_names", "") or ""
        if path and not os.path.isabs(path):
            path = os.path.join(project, path)
        # Gehost (#350): nooit een bestand buiten het eigen project lezen.
        if path and STATE.root is not None and not hosting.is_within(path, project):
            return ""
        return path

    def _filtering_section(self) -> None:
        active_count = (
            len(self._filtering.get("programme", []))
            + len(self._filtering.get("herkomst", []))
            + len(self._filtering.get("examentype", []))
        )
        with _section(
            "Filteren",
            "filter_alt",
            "Voorspel alleen een deel van je opleidingen. Alles leeg betekent: geen filter.",
            state=_count(active_count, "filter actief", "filters actief") if active_count else "alle opleidingen",
        ):
            self._filter_programme_select = (
                ui.select(
                    options=dict(self._programme_options),
                    value=[
                        filtering_io.isatcode_str(c) for c in self._filtering.get("programme", [])
                    ],
                    multiple=True,
                    with_input=True,
                    label="Opleidingen: zoek op naam of isatcode",
                )
                .props("use-chips new-value-mode=add-unique outlined")
                .classes("w-full")
            )
            self._filter_programme_select.on_value_change(self._on_filter_programme_change)
            with ui.row().classes("w-full gap-x-12 gap-y-4"):
                self._filter_herkomst_boxes = self._checkboxes(
                    "Herkomst", "herkomst", filtering_io.HERKOMST_CHOICES, self._on_filter_herkomst_change
                )
                self._filter_examentype_boxes = self._checkboxes(
                    "Examentype", "examentype", filtering_io.EXAMENTYPE_CHOICES,
                    self._on_filter_examentype_change,
                )
            self._filter_preview = ui.row().classes("items-center gap-2 no-wrap")
            self._update_filter_preview()

    def _checkboxes(self, title: str, key: str, choices, on_change) -> dict[str, ui.checkbox]:
        """Groep vinkjes voor één filter; geeft het vinkje per keuze terug."""
        boxes: dict[str, ui.checkbox] = {}
        with ui.column().classes("gap-0"):
            ui.label(title).classes("text-sm font-semibold")
            with ui.row().classes("gap-x-4 gap-y-0"):
                for choice in choices:
                    boxes[choice] = ui.checkbox(
                        choice, value=choice in self._filtering.get(key, []), on_change=on_change
                    )
        return boxes

    def _on_filter_programme_change(self, e) -> None:
        # Normaliseer naar canonieke isatcode-strings (ook handmatig getypte
        # waarden), zodat opslag en pipeline-filter matchen.
        self._filtering["programme"] = [
            filtering_io.isatcode_str(v) for v in (e.value or []) if filtering_io.isatcode_str(v)
        ]
        self._mark_dirty()
        self._update_filter_preview()

    def _on_filter_herkomst_change(self, _e) -> None:
        self._filtering["herkomst"] = [
            c for c, box in self._filter_herkomst_boxes.items() if box.value
        ]
        self._mark_dirty()
        self._update_filter_preview()

    def _on_filter_examentype_change(self, _e) -> None:
        self._filtering["examentype"] = [
            c for c, box in self._filter_examentype_boxes.items() if box.value
        ]
        self._mark_dirty()
        self._update_filter_preview()

    def _update_filter_preview(self) -> None:
        self._filter_preview.clear()
        with self._filter_preview:
            if self._student_df is None:
                ui.label(
                    "Na je eerste voorspelling zie je hier hoeveel opleidingen overblijven."
                ).classes("text-sm").style(f"color:{theme.MUTED}")
                return

            roles = self._config.get("column_roles", {})
            remaining, total = filtering_io.count_programmes(
                self._student_df,
                programme_col=roles.get("programme", "Croho groepeernaam"),
                origin_col=roles.get("origin", "Herkomst"),
                exam_col=roles.get("exam_type", "Examentype"),
                programme=self._filtering.get("programme", []),
                herkomst=self._filtering.get("herkomst", []),
                examentype=self._filtering.get("examentype", []),
            )
            if total == 0:
                return

            if remaining == total:
                color, icon, msg = theme.POSITIVE, "check_circle", f"Alle {total} opleidingen doen mee."
            elif remaining:
                color, icon, msg = theme.PRIMARY, "filter_alt", f"{remaining} van {total} opleidingen doen mee."
            else:
                color, icon, msg = theme.NEGATIVE, "error", "Geen enkele opleiding doet mee. Pas je filter aan."
            ui.icon(icon).classes("text-lg").style(f"color:{color}")
            ui.label(msg).classes("text-sm font-medium")

    def _cwf_section(self) -> None:
        from studentprognose.models.cwf import CWFParams

        mc = self._config.setdefault("model_config", {})
        defaults = CWFParams.defaults_as_dict()
        current = mc.get("cwf_params") or {}

        def _set(key: str, value) -> None:
            mc.setdefault("cwf_params", {})[key] = value
            self._mark_dirty()

        with _section(
            "CWF-model",
            "verified",
            "Zo rekent het model. De standaardwaarden zijn een goed begin; pas ze alleen aan als "
            "je het effect daarna controleert op de pagina Benchmark.",
            opened=True,
        ):
            with ui.element("div").classes("sp-fields"):
                for key, label, low, high, step, help_text in _CWF_FIELDS:
                    field = ui.number(
                        label=label, value=current.get(key, defaults[key]), min=low, max=high, step=step
                    ).props("outlined")
                    field.props["hint"] = help_text

                    def _on_change(e, k=key) -> None:
                        if e.value is not None:
                            whole = isinstance(defaults[k], int)
                            _set(k, int(e.value) if whole else float(e.value))

                    field.on_value_change(_on_change)

                start = ui.number(
                    label="Leren vanaf collegejaar",
                    value=current.get("training_start_year") or mc.get("min_training_year", 2016),
                    min=1990,
                    max=2100,
                    step=1,
                    precision=0,
                ).props("outlined")
                start.props["hint"] = HELP["min_training_year"]

                def _on_start(e) -> None:
                    if e.value is None:
                        return
                    # Het algemene beginjaar bepaalt ook wat Uitvoeren laat zien.
                    mc["min_training_year"] = int(e.value)
                    if current.get("training_start_year") is not None:
                        _set("training_start_year", None)
                    self._mark_dirty()

                start.on_value_change(_on_start)

            ui.switch(
                "Aanmeldingen met onbekende herkomst verdelen over NL, EER en Niet-EER",
                value=current.get("redistribute_unknown_origin", True),
                on_change=lambda e: _set("redistribute_unknown_origin", bool(e.value)),
            )

    def _nf_section(self) -> None:
        with _section(
            "Numerus fixus",
            "lock",
            "Opleidingen met een maximum aantal plaatsen. De voorspelling komt daar nooit boven.",
            state=_count(len(self._nf_rows), "opleiding", "opleidingen") if self._nf_rows else "geen",
        ):
            self._nf_container = ui.column().classes("w-full gap-2")
            self._render_nf_rows()
            ui.button("Opleiding toevoegen", icon="add", on_click=self._add_nf_row).props("outline")

    def _excl_section(self) -> None:
        n = len(config_io.excluded_years(self._excl_rows))
        with _section(
            "Jaren uitsluiten",
            "event_busy",
            "Laat het model niet leren van een jaar dat sterk afwijkt. Het jaar dat je voorspelt "
            "wordt nooit uitgesloten.",
            state=_count(n, "jaar", "jaren") if n else "geen",
        ):
            self._excl_years_chips = ui.row().classes("gap-2")
            self._render_excl_year_chips()
            self._new_year_input = None
            if self._selectable_years:
                options = self._available_year_options()
                with ui.row().classes("items-center gap-2"):
                    self._new_year_input = (
                        ui.select(options, value=(options[0] if options else None), label="Jaar")
                        .props("dense outlined")
                        .classes("w-32")
                    )
                    ui.button("Uitsluiten", icon="add", on_click=self._add_excl_year).props("outline")
                    covid = [y for y in (2020, 2021) if y in self._selectable_years]
                    if covid:
                        years = " en ".join(str(y) for y in covid)
                        ui.button(f"Coronajaren ({years})", on_click=self._add_covid_years).props("flat")
                ui.label(
                    f"Je kunt kiezen uit de jaren in je bestanden: {self._selectable_years[0]}–"
                    f"{self._selectable_years[-1]}."
                ).classes("text-sm").style(f"color:{theme.MUTED}")
            else:
                info_banner("Upload eerst je telbestanden en oktober-bestand. Daarna kun je hier jaren kiezen.")

            with ui.expansion("Preciezer: alleen een herkomst, examentype of opleiding").props(
                "dense"
            ).classes("w-full"):
                with ui.column().classes("w-full gap-2 pt-2"):
                    self._excl_container = ui.column().classes("w-full gap-2")
                    self._render_excl_rows()
                    ui.button("Regel toevoegen", icon="add", on_click=self._add_excl_row).props("outline")

    def _runtime_section(self) -> None:
        source = self._config.setdefault("cumulative_input", {})
        runtime = self._config.setdefault("runtime", {})
        cores = os.cpu_count() or 1
        with _section("Verwerking", "settings", "Alleen nodig bij een afwijkend bronbestand of een gedeelde computer."):
            self._adv_switch(
                "Rijen per opleiding en week optellen", source, "aggregate", True, help=HELP["aggregate"]
            )
            self._adv_switch(
                "Verwijderde rijen overslaan", source, "drop_deleted", True, help=HELP["drop_deleted"]
            )
            if not hosting.is_hosted():
                cpu = (
                    ui.number(
                        label=f"Rekenkernen (leeg = automatisch, maximaal {cores})",
                        value=runtime.get("cpu_count"),
                        min=1,
                        max=cores,
                        step=1,
                    )
                    .props("outlined clearable")
                    .classes("w-full max-w-md")
                )
                cpu.props["hint"] = HELP["cpu_count"]

                def _on_cpu_change(e) -> None:
                    if e.value is None:
                        runtime["cpu_count"] = None
                    else:
                        runtime["cpu_count"] = max(1, min(int(e.value), cores))
                        if int(e.value) != runtime["cpu_count"]:
                            cpu.set_value(runtime["cpu_count"])
                    self._mark_dirty()

                cpu.on_value_change(_on_cpu_change)

    def _adv_switch(self, label, target, key, default, *, help=None) -> None:
        with ui.column().classes("gap-0"):
            sw = ui.switch(label, value=target.get(key, default))
            if help:
                ui.label(help).classes("text-sm pl-12").style(f"color:{theme.MUTED}")

        def _on_change(e) -> None:
            target[key] = e.value
            self._mark_dirty()

        sw.on_value_change(_on_change)

    def _validation_section(self) -> None:
        telbestand_cfg = self._config.setdefault("validation", {}).setdefault(
            "telbestand", {}
        )
        sep_val = telbestand_cfg.get("separator", ";")
        with _section(
            "Controle van je telbestanden",
            "fact_check",
            "Voor elke voorspelling controleert de tool je telbestanden. Pas dit aan als jouw "
            "bestanden een andere vorm hebben, zoals een export uit een database.",
            state=f"kolommen gescheiden door een {_separator_name(sep_val)}",
        ):
            with ui.row().classes("w-full gap-4 flex-wrap mb-4"):
                current_sep = telbestand_cfg.get("separator", ";")
                sep_options = {";": "Puntkomma (;) van Studielink", ",": "Komma (,) uit een database"}
                # Het scheidingsteken is vrije tekst in configuration.json — een
                # afwijkende waarde (niet ';' of ',') tonen we alsnog als optie,
                # zodat de keuzelijst hem niet stilzwijgend overschrijft.
                sep_options.setdefault(current_sep, current_sep)
                sep_select = (
                    ui.select(
                        options=sep_options,
                        value=current_sep,
                        label="Scheidingsteken",
                    )
                    .props("outlined")
                    .classes("w-64")
                )
                sep_select.tooltip(HELP["validation_separator"])

                def _on_sep(e) -> None:
                    telbestand_cfg["separator"] = e.value
                    self._mark_dirty()

                sep_select.on_value_change(_on_sep)

                col_input = (
                    ui.input(
                        value=telbestand_cfg.get("programme_column", "Groepeernaam"),
                        label="Kolom met de opleiding",
                    )
                    .props("outlined")
                    .classes("w-64")
                )
                col_input.tooltip(HELP["validation_programme_column"])

                def _on_col(e) -> None:
                    telbestand_cfg["programme_column"] = e.value
                    self._mark_dirty()

                col_input.on_value_change(_on_col)

            self._render_string_list_field(
                title="Toegestane herkomstcodes",
                help=HELP["validation_herkomst_allowed"],
                items=telbestand_cfg.setdefault("herkomst_allowed", ["N", "E", "R"]),
                placeholder="Bijvoorbeeld N",
            )
            self._render_string_list_field(
                title="Verplichte kolommen",
                help=HELP["validation_required_columns"],
                items=telbestand_cfg.setdefault(
                    "required_columns",
                    [
                        "Studiejaar", "Isatcode", "Groepeernaam", "Aantal",
                        "meercode_V", "Status", "Herinschrijving", "Hogerejaars",
                        "Herkomst",
                    ],
                ),
                placeholder="Bijvoorbeeld Isatcode",
            )

    def _render_string_list_field(
        self, *, title: str, help: str, items: list[str], placeholder: str
    ) -> None:
        """Bewerkbare lijst van strings: chips + een toevoeg-invoerveld.

        ``items`` is de *levende* lijst uit de configuratie zelf — muteren
        houdt ``self._config`` meteen in sync, zonder aparte write-back stap.
        """
        with ui.column().classes("w-full gap-2"):
            ui.label(title).classes("text-sm font-semibold")
            chips_container = ui.row().classes("gap-2")

            def _render_chips() -> None:
                chips_container.clear()
                with chips_container:
                    if not items:
                        ui.label("Leeg: de standaard geldt.").classes("text-sm").style(
                            f"color:{theme.MUTED}"
                        )
                    for val in list(items):
                        self._chip(val, lambda _e, v=val: _remove(v))

            def _remove(val: str) -> None:
                if val in items:
                    items.remove(val)
                _render_chips()
                self._mark_dirty()

            def _add() -> None:
                val = (new_input.value or "").strip()
                if not val:
                    return
                if val in items:
                    ui.notify(f"'{val}' staat al in de lijst.", type="warning")
                    return
                items.append(val)
                new_input.set_value("")
                _render_chips()
                self._mark_dirty()

            _render_chips()

            with ui.row().classes("items-center gap-2"):
                new_input = (
                    ui.input(placeholder=placeholder)
                    .props("dense outlined")
                    .classes("w-56")
                )
                new_input.on("keydown.enter", _add)
                ui.button("Toevoegen", icon="add", on_click=_add).props(
                    "dense outline"
                )
            if help:
                ui.label(help).classes("text-sm").style(f"color:{theme.MUTED}")

    # ─── Dynamische tabellen ──────────────────────────────────────────────────

    def _render_nf_rows(self) -> None:
        self._nf_container.clear()
        with self._nf_container:
            if not self._nf_rows:
                ui.label("Nog geen opleidingen.").classes(
                    "text-sm"
                ).style(f"color:{theme.MUTED}")
                return
            for row in self._nf_rows:
                with ui.row().classes("w-full items-center gap-2 no-wrap"):
                    key_val = filtering_io.isatcode_str(row.get("key"))
                    key_opts = dict(self._programme_options)
                    if key_val and key_val not in key_opts:
                        key_opts[key_val] = key_val
                    key_in = (
                        ui.select(
                            options=key_opts,
                            value=key_val or None,
                            with_input=True,
                            label="Opleiding",
                        )
                        .props("dense outlined new-value-mode=add-unique")
                        .classes("grow")
                    )
                    key_in.on_value_change(
                        lambda e, r=row: (
                            r.update(key=filtering_io.isatcode_str(e.value)),
                            self._mark_dirty(),
                        )
                    )
                    val_in = (
                        ui.number(value=row["value"], label="Plaatsen")
                        .props("dense outlined")
                        .classes("w-36")
                    )
                    val_in.on_value_change(
                        lambda e, r=row: (r.update(value=e.value), self._mark_dirty())
                    )
                    ui.button(
                        icon="delete",
                        on_click=lambda r=row: self._remove_nf_row(r),
                    ).props('flat round color=dark aria-label="Verwijderen"')

    def _add_nf_row(self) -> None:
        self._nf_rows.append({"key": "", "value": 0})
        self._render_nf_rows()
        self._mark_dirty()

    def _remove_nf_row(self, row: dict) -> None:
        self._nf_rows.remove(row)
        self._render_nf_rows()
        self._mark_dirty()

    _EXCL_FIELDS = ["year", "herkomst", "examentype", "opleiding"]

    def _render_excl_rows(self) -> None:
        self._excl_container.clear()
        with self._excl_container:
            if not self._excl_rows:
                ui.label("Nog geen regels.").classes(
                    "text-sm"
                ).style(f"color:{theme.MUTED}")
                return
            for row in self._excl_rows:
                with ui.row().classes("w-full items-center gap-2 no-wrap"):
                    for field in self._EXCL_FIELDS:
                        inp = (
                            ui.input(
                                {"year": "Jaar"}.get(field, field.capitalize()),
                                value=str(row.get(field, "")),
                                placeholder=_EXCL_PLACEHOLDERS.get(field, field),
                            )
                            .props("dense outlined")
                            .classes("grow")
                        )
                        inp.tooltip(HELP.get(f"excl_{field}", field))
                        inp.on_value_change(
                            lambda e, r=row, f=field: (
                                r.update({f: e.value}),
                                self._mark_dirty(),
                            )
                        )
                    ui.button(
                        icon="delete",
                        on_click=lambda r=row: self._remove_excl_row(r),
                    ).props('flat round color=dark aria-label="Verwijderen"')

    def _add_excl_row(self) -> None:
        self._excl_rows.append({})
        self._render_excl_rows()
        self._mark_dirty()

    def _remove_excl_row(self, row: dict) -> None:
        self._excl_rows.remove(row)
        self._render_excl_rows()
        self._mark_dirty()

    # ─── JSON-tabblad ────────────────────────────────────────────────────────

    def _build_json(self) -> None:
        ui.label(
            "Het hele configuratiebestand, ook de onderdelen die niet op de andere tabbladen "
            "staan. Hier bewaar je zelf, met de knop onderaan."
        ).classes("text-sm").style("max-width:75ch")
        self._json_text: dict = {"content": {"json": self._config}, "errors": None}

        def _on_change(e) -> None:
            self._json_text = {"content": e.content, "errors": e.errors}

        self._json_editor = (
            ui.json_editor({"content": {"json": self._config}}, on_change=_on_change)
            .classes("w-full")
            .style("height:560px")
        )
        self._json_save_error = ui.column().classes("w-full gap-1")
        ui.button("JSON opslaan", icon="save", on_click=self._save_json_tab).props("outline")

    def _save_json_tab(self) -> None:
        """Controleer de inhoud van de JSON-editor en schrijf die naar schijf.

        Daarna herlaadt de pagina, zodat Basis en Geavanceerd de nieuwe waarden tonen.
        """
        self._json_save_error.clear()
        content = self._json_text["content"] or {}
        try:
            # De editor geeft in de tekstweergave tekst terug, anders een object.
            raw = content["text"] if "text" in content else json.dumps(content.get("json"))
            parsed = config_io.parse_json(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            self._show_json_error(f"Dit is geen geldige JSON: {exc}")
            return

        errors = config_io.validate_config(parsed)
        if errors:
            for err in errors:
                self._show_json_error(err)
            return

        # Een geplande automatische opslag van een ander tabblad mag dit niet overschrijven.
        self._dirty_gen += 1
        try:
            config_io.save_config(self._path, parsed)
        except OSError as exc:
            ui.notify(f"Opslaan mislukt: {exc}", type="negative")
            return

        STATE.config_saved = True
        ui.notify("Opgeslagen.", type="positive")
        ui.navigate.reload()

    def _show_json_error(self, message: str) -> None:
        with self._json_save_error:
            ui.label(message).classes("sp-error")

    # ─── Validatie & opslaan ──────────────────────────────────────────────────

    def _sync_dynamic_into_config(self) -> None:
        self._config["numerus_fixus"] = {
            r["key"]: int(r["value"]) if r["value"] is not None else 0
            for r in self._nf_rows
            if r["key"]
        }
        cleaned = []
        for row in self._excl_rows:
            item = {k: v for k, v in row.items() if v not in ("", None)}
            if item:
                cleaned.append(item)
        self._config["excluded_data_points"] = cleaned

    def _save(self, *, notify: bool = True) -> bool:
        """Valideer en schrijf configuratie + filtering naar schijf.

        Args:
            notify: Toon een notificatie bij validatiefouten of schrijffouten.
                De debounced auto-save geeft ``False`` mee, zodat tussentijdse
                (nog onvolledige) waarden tijdens het typen geen foutmeldingen
                opleveren; alleen een expliciete opslag ('Volgende') is luid.

        Returns:
            ``True`` als er daadwerkelijk is opgeslagen, anders ``False``.
        """
        self._sync_dynamic_into_config()
        errors = config_io.validate_config(self._config)
        if errors:
            if notify:
                ui.notify("Nog niet opgeslagen. " + " ".join(errors), type="negative")
            return False
        filter_errors = filtering_io.validate_filtering(self._filtering_data)
        if filter_errors:
            if notify:
                for err in filter_errors:
                    ui.notify(err, type="negative")
            return False
        try:
            config_io.save_config(self._path, self._config)
            filtering_io.save_filtering(STATE.filtering_path, self._filtering_data)
        except OSError as exc:
            if notify:
                ui.notify(f"Opslaan mislukt: {exc}", type="negative")
            return False
        STATE.config_saved = True
        return True

    def _on_institution_change(self, e) -> None:
        self._config["institution_filter"] = _institution_choice(e.value)
        self._inst_empty_hint.set_visibility(not self._config["institution_filter"])
        self._mark_dirty()

    # ─── Dirty-tracking ───────────────────────────────────────────────────────

    def _on_next_click(self) -> None:
        # Expliciete opslag: luid (toont eventuele validatiefouten). Invalideer
        # een eventueel geplande auto-save zodat die niet dubbel schrijft.
        self._dirty_gen += 1
        if self._save(notify=True):
            ui.navigate.to(nav.next_route("/config"))

    def _mark_dirty(self) -> None:
        """Markeer de config als gewijzigd en plan een stille, debounced auto-save.

        Elke wijziging verschuift de save ``_AUTOSAVE_DELAY_S`` seconden naar
        achteren via een generatieteller: alleen de laatste geplande save van een
        reeks snelle wijzigingen voert daadwerkelijk uit. Zo valideert en schrijft
        de editor niet langer bij élke slider-tick of toetsaanslag.
        """
        self._dirty_gen += 1
        gen = self._dirty_gen
        ui.timer(_AUTOSAVE_DELAY_S, lambda: self._flush_autosave(gen), once=True)

    def _flush_autosave(self, gen: int) -> None:
        """Voer de auto-save uit als er ondertussen geen nieuwere wijziging kwam."""
        if gen == self._dirty_gen:
            self._save(notify=False)
