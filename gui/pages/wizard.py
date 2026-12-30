"""Init-wizard (#266, #data-upload): zet een nieuw project op en upload inputdata.

Vier sub-stappen:
  1. Projectmap kiezen
  2. Bevestigen wat aangemaakt wordt
  3. Aanmaken + optioneel demodata downloaden
  4. Bestanden uploaden en controleren
"""

from __future__ import annotations

import asyncio
import datetime
import json
import os
from collections.abc import Callable

from nicegui import ui

from gui import demodata, hosting, nav, theme
from gui.components.connection import run_once_connected
from gui.components.file_picker import DirectoryPicker
from gui.components.layout import page_shell
from gui.components.log_stream import ProcessPanel
from gui.components.states import error_banner, info_banner, section_title
from gui.data_upload import (
    FileCheckResult,
    FileStatus,
    OverlapInfo,
    TelCoverage,
    compute_overlap,
    compute_tel_coverage,
    delete_oktober,
    delete_telbestand,
    load_project_col_map,
    revalidate_oktober,
    revalidate_telbestand,
    save_and_validate_oktober,
    save_and_validate_telbestand,
    save_project_col_map,
    scan_existing_files,
)
from gui.state import STATE

# Formaatpreview per uploadzone: (kolomnaam, beschrijving, voorbeeldwaarde)
_TEL_PREVIEW: dict = {
    "title": "Zo ziet een telbestand eruit",
    "description": "Wekelijkse Studielink-export met vooraanmeldingen per opleiding, aanmeldstatus en herkomst. Één CSV-bestand per rapportageweek.",
    "note": "CSV · puntkomma- of kommagescheiden · één bestand per rapportageweek",
    "filenames": [
        ("telbestandY2024W10.csv",                 "instellingsformaat"),
        ("telbestand_sl_20241007_v01_2024.csv",    "SQL-export (datum eerst)"),
        ("Telbestand_SL_2020_V96_20210802.csv",    "SQL-export (jaar eerst)"),
    ],
    "columns": [
        ("Studiejaar",      "Collegejaar (integer)",             "2024"),
        ("Isatcode",        "CROHO-opleidingscode",              "55604"),
        ("Aantal",          "Aantal aanmelders / inschrijvingen", "3"),
        ("meercode_V",      "Meerdere aanmeldingen",             "N / J"),
        ("Status",          "Aanmeldstatus-code",                "00"),
        ("Herinschrijving", "Herinschrijving",                   "N / J"),
        ("Hogerejaars",     "Hogerejaars",                       "N / J"),
        ("Herkomst",        "Nationaliteitscategorie",           "N / E / R"),
    ],
}

# Herkomst per uploadzone: waar de eindgebruiker het bestand vandaan haalt.
# label = leverancier, detail = korte instructie, url = optionele externe link.
_TEL_SOURCE: dict = {
    "label": "Studielink",
    "icon": "cloud_upload",
    "detail": (
        "Wekelijkse telbestanden. Vraag ze op bij het Studielink-aansluitpunt "
        "of -beheerder binnen je instelling."
    ),
    "url": "https://studielink.tignl.eu/documentatie-en-videos/documenten/",
    "url_label": "Handleiding Telbestand bij Studielink",
}

_OKT_SOURCE: dict = {
    "label": "Je eigen instelling",
    "icon": "account_balance",
    "detail": (
        "Genereer dit uit het studentinformatiesysteem of datawarehouse van je "
        "instelling."
    ),
    "url": None,
    "url_label": None,
}

_OKT_PREVIEW: dict = {
    "title": "Zo ziet het oktober-bestand eruit",
    "description": "Werkelijke eerstejaars inschrijvingen per opleiding en herkomstgroep, peildatum 1 oktober. Aangeleverd door de instelling vanuit het studentinformatiesysteem of datawarehouse.",
    "note": "Excel (.xlsx) · peildatum 1 oktober · één rij per opleiding × herkomstgroep",
    "filenames": [
        ("oktober_bestand.xlsx", "elke .xlsx-naam is toegestaan — wordt hernoemd bij upload"),
    ],
    "columns": [
        ("Collegejaar",                "Academisch jaar",             "2024"),
        ("Isatcode",                   "CROHO-opleidingscode",        "55604"),
        ("Aantal eerstejaars croho",   "Eerstejaars per opleiding",   "125"),
        ("EER-NL-nietEER",             "Herkomstgroep",               "NL / EER / niet-EER"),
        ("Examentype code",            "Type opleiding",              "B / M"),
        ("Aantal Hoofdinschrijvingen", "Totaal hoofdinschrijvingen",  "438"),
    ],
}


def _format_preview_html(preview: dict) -> str:
    """HTML-tabel met de verwachte bestandsnamen en kolommen."""
    names = "".join(
        f"<div><code>{name}</code> <span>{label}</span></div>"
        for name, label in preview.get("filenames", [])
    )
    rows = "".join(
        f"<tr><td><code>{column}</code></td><td>{meaning}</td><td><code>{example}</code></td></tr>"
        for column, meaning, example in preview["columns"]
    )
    return (
        f'<div class="sp-format"><b>{preview["title"]}</b><p>{preview["description"]}</p>'
        f"<h4>Bestandsnaam</h4>{names}<h4>Kolommen</h4>"
        "<table><thead><tr><th>Kolom</th><th>Betekenis</th><th>Voorbeeld</th></tr></thead>"
        f'<tbody>{rows}</tbody></table><p>{preview["note"]}</p></div>'
    )


# Visuele configuratie per FileStatus.
_STATUS_VISUAL: dict[FileStatus, tuple[str, str, str]] = {
    FileStatus.CHECKING: ("hourglass_top", theme.INFO,     "Controleren…"),
    FileStatus.VALID:    ("check_circle",  theme.POSITIVE, "Geldig"),
    FileStatus.WARNINGS: ("warning",       theme.INK,  "Geldig (met opmerkingen)"),
    FileStatus.ERRORS:   ("error",         theme.NEGATIVE, "Fouten gevonden"),
}


_CSS = f"""
.sp-format {{ font-size: 13px; line-height: 1.5; overflow-x: auto; }}
.sp-format h4 {{ font-size: 12px; font-weight: 700; margin: 12px 0 4px; }}
.sp-format p {{ margin: 6px 0; color: {theme.MUTED}; }}
.sp-format span {{ color: {theme.MUTED}; }}
.sp-format table {{ border-collapse: collapse; width: 100%; }}
.sp-format th {{ text-align: left; font-size: 12px; color: {theme.MUTED}; padding: 0 14px 4px 0; }}
.sp-format td {{ padding: 4px 14px 4px 0; border-top: 1px solid {theme.LINE}; vertical-align: top; }}
.sp-format code {{ font-size: 12.5px; white-space: nowrap; }}
.sp-cover {{ background: {theme.PAGE}; border: 1px solid {theme.LINE}; border-radius: 14px;
  padding: 16px 18px; font-size: 13px; overflow-x: auto; }}
.sp-cover-head {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px 16px; margin-bottom: 12px; }}
.sp-cover-row {{ display: flex; align-items: center; gap: 10px; margin-top: 6px; }}
.sp-cover-row > span {{ width: 96px; flex: none; font-variant-numeric: tabular-nums; }}
.sp-weeks {{ display: grid; grid-template-columns: repeat(52, minmax(0, 9px)); gap: clamp(0px, .2vw, 2px); flex: 1; }}
.sp-weeks i {{ height: 16px; border-radius: 3px; background: {theme.SURFACE}; }}
.sp-weeks i.on {{ background: {theme.PRIMARY}; }}
.sp-weeks i.gap {{ background: {theme.NEGATIVE}; }}
.sp-years {{ display: flex; flex-wrap: wrap; gap: 4px; }}
.sp-years i {{ font-style: normal; font-size: 12px; min-width: 46px; text-align: center; padding: 5px 4px;
  border-radius: 8px; border: 1px dashed {theme.LINE}; color: {theme.MUTED}; }}
.sp-years i.on {{ border: 1px solid transparent; color: {theme.INK}; font-weight: 600; background: {theme.TINT_BLUE}; }}
.sp-years.both i.on {{ background: {theme.TINT_GREEN}; }}
.sp-key {{ display: inline-flex; align-items: center; gap: 6px; margin-right: 14px; font-size: 12px; }}
.sp-key i {{ width: 11px; height: 11px; border-radius: 3px; }}
.sp-upload .q-uploader__list, .sp-upload .q-uploader__subtitle {{ display: none !important; }}
.sp-upload .q-uploader__header-content {{ padding: 18px; }}
.sp-upload .q-uploader__title {{ font-size: 15px; font-weight: 600; line-height: 1.4; white-space: normal; }}
.sp-upload .q-uploader__header .q-btn {{ background: {theme.PRIMARY}; color: #fff; border-radius: 50%; padding: 10px; }}
"""


#: Eerste week van een nieuw aanmeldseizoen.
_TURNOVER_WEEK = 39


def _coverage_html(cov: TelCoverage) -> str:
    """Welke weken er aan telbestanden zijn, met de gaten erin."""
    present = [(year, week) for year, weeks in cov.present.items() for week in weeks]
    first, last, gaps = min(present), max(present), set(cov.gaps)
    # Ontbreekt alleen de eerste week van het seizoen, dan is dat geen gat waar de
    # gebruiker iets aan moet doen: het model kan zonder.
    turnover = any(week == _TURNOVER_WEEK for _year, week in gaps)
    gaps = {gap for gap in gaps if gap[1] != _TURNOVER_WEEK}
    n = len(gaps)
    verdict = (
        f"<b>{n} {'week ontbreekt' if n == 1 else 'weken ontbreken'}</b>"
        if n
        else "geen gaten"
    )

    def _week(year: int, week: int) -> str:
        if (year, week) in gaps:
            return f'<i class="gap" title="Week {week} van {year} ontbreekt"></i>'
        if week in cov.present.get(year, set()):
            return f'<i class="on" title="Week {week} van {year}"></i>'
        return "<i></i>"

    rows = "".join(
        f'<div class="sp-cover-row"><span style="width:40px">{year}</span><div class="sp-weeks">'
        + "".join(_week(year, week) for week in range(1, 53))
        + "</div></div>"
        for year in cov.years
    )
    missing = ""
    if n:
        shown = ", ".join(f"week {week} van {year}" for year, week in sorted(gaps)[:10])
        more = f" en nog {n - 10}" if n > 10 else ""
        missing = (
            f'<div style="margin:12px 0 8px">Ontbreekt: {shown}{more}.</div>'
            f'<span class="sp-key"><i style="background:{theme.PRIMARY}"></i>aanwezig</span>'
            f'<span class="sp-key"><i style="background:{theme.NEGATIVE}"></i>ontbreekt</span>'
        )
    if turnover:
        missing += (
            f'<div style="margin-top:12px">Week {_TURNOVER_WEEK} is er niet altijd bij. Dat is '
            "de wisseling van het collegejaar; het model kan zonder.</div>"
        )
    return (
        '<div class="sp-cover"><div class="sp-cover-head">'
        f"<b>Week {first[1]} van {first[0]} tot en met week {last[1]} van {last[0]}</b>"
        f"<span>{cov.total} {'bestand' if cov.total == 1 else 'bestanden'}, {verdict}</span>"
        f"</div>{rows}{missing}</div>"
    )


#: Minimum aantal overlappende jaren → (kleurklasse, oordeel, advies).
_OVERLAP_ADVICE: list[tuple[int, str, str, str]] = [
    (6, "positive", "Uitstekend", "Ruim genoeg om de voorspelling op te baseren."),
    (4, "positive", "Goed", "Een goede basis voor de voorspelling."),
    (3, "warning", "Voldoende", "Bruikbaar, maar met meer jaren wordt de voorspelling beter."),
    (2, "warning", "Minimaal", "Voeg liefst meer jaren toe."),
    (1, "negative", "Te weinig", "Eén jaar is te weinig voor een betrouwbare voorspelling."),
    (0, "negative", "Geen overlap", "Controleer of beide bestanden over dezelfde jaren gaan."),
]


def _overlap_html(info: OverlapInfo) -> str:
    """Voor welke jaren er zowel aanmeldingen als werkelijke instroom zijn."""
    n = len(info.intersection)
    _min, color, verdict, advice = next(a for a in _OVERLAP_ADVICE if n >= a[0])
    window = f" Het model leert van {info.intersection[0]}–{info.intersection[-1]}." if n else ""

    def _row(label: str, years: list[int], css: str = "") -> str:
        cells = "".join(
            f'<i class="{"on" if year in years else ""}">{year}</i>' for year in info.year_range
        )
        return f'<div class="sp-cover-row"><span>{label}</span><div class="sp-years {css}">{cells}</div></div>'

    return (
        '<div class="sp-cover"><div class="sp-cover-head"><b>Welke jaren zijn compleet?</b>'
        f'<span class="sp-pill {color}">{verdict}: {n} jaar</span></div>'
        + _row("Telbestanden", info.tel_years)
        + _row("Oktober", info.okt_years)
        + _row("<b>Allebei</b>", info.intersection, "both")
        + f'<div style="margin-top:12px">{advice}{window}</div></div>'
    )


def create() -> None:
    """Registreer de route ``/wizard``."""
    nav.register_route("/wizard")

    @ui.page("/wizard")
    def wizard_page() -> None:
        ui.add_css(_CSS)
        with page_shell(active="/wizard", title="Project"):
            if STATE.is_initialised:
                section_title(
                    "Project",
                    "Beheer hier de bestanden van dit project.",
                )
                _WizardView(locked_folder=True)
            else:
                section_title(
                    "Nieuw project",
                    "Zet een project op en upload je bestanden.",
                )
                _WizardView()


# ---------------------------------------------------------------------------
# Upload-zone component
# ---------------------------------------------------------------------------

class _UploadZone:
    """Upload-zone voor één bestandstype met directe validatiefeedback."""

    # Boven deze drempel wordt de bestandslijst ingeklapt getoond.
    _COLLAPSE_THRESHOLD = 5

    def __init__(
        self,
        *,
        title: str,
        description: str,
        hint: str,
        icon: str,
        required: bool,
        accept: str,
        multiple: bool,
        project_dir_getter: Callable[[], str],
        validate_fn: Callable[[str, str, bytes], FileCheckResult],
        on_change: Callable[[], None],
        delete_fn: Callable[[str, str], None] | None = None,
        format_preview: dict | None = None,
        source: dict | None = None,
        allow_folder_mode: bool = False,
    ) -> None:
        self._project_dir_getter = project_dir_getter
        self._validate_fn = validate_fn
        self._on_change = on_change
        self._delete_fn = delete_fn
        self._format_preview = format_preview
        self._source = source
        self._results: dict[str, FileCheckResult] = {}
        self._collapsed: bool = True
        self._folder_mode: bool = False
        self._allow_folder_mode = allow_folder_mode
        self._zone_uid = str(id(self))
        self._multiple = multiple
        self._folder_input_id: str = f"sp-fi-{id(self)}"
        # Placeholders ingevuld in _build
        self._hint_label = None
        self._file_upload_el = None
        self._folder_container = None
        self._btn_files = None
        self._btn_folder = None
        self._build(title, description, hint, icon, required, accept, multiple)

    # --- Public interface ---------------------------------------------------

    def load_existing(
        self,
        existing: dict[str, FileCheckResult] | FileCheckResult | None,
    ) -> None:
        if isinstance(existing, dict):
            self._results = dict(existing)
        elif existing is not None:
            self._results[existing.filename] = existing
        self._refresh_results()

    def update_result(self, filename: str, result: FileCheckResult) -> None:
        """Vervang het validatieresultaat voor *filename* en herrender de lijst."""
        self._results[filename] = result
        self._refresh_results()

    @property
    def has_valid(self) -> bool:
        return any(
            r.status in (FileStatus.VALID, FileStatus.WARNINGS)
            for r in self._results.values()
        )

    @property
    def count(self) -> int:
        return len(self._results)

    @property
    def valid_count(self) -> int:
        return sum(
            1 for r in self._results.values()
            if r.status in (FileStatus.VALID, FileStatus.WARNINGS)
        )

    # --- Build -------------------------------------------------------------

    def _render_source(self, src: dict) -> None:
        """Toon waar je dit bestand vandaan haalt."""
        with ui.row().classes("w-full items-start gap-3 no-wrap px-4 py-3").style(
            f"background:{theme.TINT_BLUE}66; border-radius:14px;"
        ):
            ui.icon(src["icon"]).classes("text-lg flex-none mt-0.5").style(f"color:{theme.PRIMARY}")
            with ui.column().classes("gap-0.5 grow min-w-0"):
                ui.label(f"Waar haal je dit? {src['label']}").classes("text-sm font-semibold")
                ui.label(src["detail"]).classes("text-sm")
                if src.get("url"):
                    ui.link(src["url_label"], src["url"], new_tab=True).classes("text-sm font-medium")

    def _build(
        self,
        title: str,
        description: str,
        hint: str,
        icon: str,
        required: bool,
        accept: str,
        multiple: bool,
    ) -> None:
        with (
            ui.card()
            .classes("w-full")
        ):
            with ui.row().classes("w-full items-start justify-between gap-2 mb-1 no-wrap"):
                with ui.row().classes("items-center gap-2 no-wrap"):
                    ui.icon(icon).classes("text-2xl").style(f"color: {theme.ACCENT}")
                    with ui.column().classes("gap-0"):
                        ui.label(title).classes("font-semibold")
                        ui.label(description).classes("text-sm").style(f"color:{theme.MUTED}")
                badge_text = "Vereist" if required else "Optioneel"
                badge_color = "accent" if required else "grey-6"
                self._badge = ui.badge(badge_text).props(
                    f"color={badge_color}"
                ).classes("text-xs self-start mt-1 flex-none")

            # Herkomst-strip: waar de gebruiker dit bestand vandaan haalt.
            if self._source:
                self._render_source(self._source)

            # Mode-toggle: bestanden vs. map (alleen bij multiple uploads)
            if self._allow_folder_mode:
                with ui.row().classes("items-center gap-2 mb-2"):
                    ui.label("Uploaden als").classes("text-sm")
                    self._btn_files = (
                        ui.button("Bestanden", icon="upload_file",
                                  color=None, on_click=lambda: self._switch_mode(False))
                        .props("dense flat")
                        .classes("sp-seg is-on")
                    )
                    self._btn_folder = (
                        ui.button("Map", icon="folder_open",
                                  color=None, on_click=lambda: self._switch_mode(True))
                        .props("dense flat")
                        .classes("sp-seg")
                    )

            if hint:
                self._hint_label = ui.label(hint).classes("text-sm").style(f"color:{theme.MUTED}")

            # Bestandsuploader (standaard zichtbaar)
            self._file_upload_el = (
                ui.upload(
                    label=f"Sleep {'je bestanden' if multiple else 'je bestand'} hierheen, of klik op +",
                    on_upload=self._handle_upload,
                    multiple=multiple,
                    auto_upload=True,
                    # Gehost (#350) een maximale bestandsgrootte; lokaal geen.
                    max_file_size=hosting.get_config().max_upload_bytes,
                    on_rejected=lambda: ui.notify(
                        "Bestand te groot: maximaal "
                        f"{hosting.get_config().max_upload_mb} MB.",
                        type="negative",
                    ),
                )
                .props(f"flat accept='{accept}' aria-label='{title} uploaden'")
                .classes("w-full sp-upload")
            )

            # Mapuploader: volledig native HTML input (buiten Quasar zodat
            # webkitdirectory betrouwbaar werkt).
            if self._allow_folder_mode:
                uid = self._zone_uid
                fid = self._folder_input_id
                ui.add_body_html(f"""
<script>
async function _spfu{uid}(inp) {{
  var files = [].slice.call(inp.files).filter(function(f) {{
    var n = f.name.toLowerCase();
    return n.indexOf('telbestand') >= 0 && n.slice(-4) === '.csv';
  }});
  if (!files.length) {{ emitEvent('sp_fnm_{uid}', {{}}); inp.value = ''; return; }}
  for (var i = 0; i < files.length; i++) {{
    var f = files[i];
    emitEvent('sp_fck_{uid}', {{fn: f.name.toLowerCase()}});
    var fd = new FormData();
    fd.append('file', f, f.name);
    var el = document.getElementById('{fid}');
    var pd = el ? (el.dataset.pd || '') : '';
    try {{
      var r = await fetch('/api/upload-telbestand?project_dir=' + encodeURIComponent(pd), {{method:'POST',body:fd}});
      emitEvent('sp_fr_{uid}', await r.json());
    }} catch(e) {{
      emitEvent('sp_fr_{uid}', {{filename:f.name.toLowerCase(),status:'errors',
        hard_errors:['Upload mislukt: '+String(e)],soft_errors:[],warnings:[],row_count:null}});
    }}
  }}
  inp.value = '';
}}
</script>
<input type="file" id="{fid}" webkitdirectory multiple style="display:none"
       onchange="_spfu{uid}(this)">
""")
                ui.on(f"sp_fr_{uid}", self._on_folder_result)
                ui.on(f"sp_fnm_{uid}", lambda _: self._on_folder_no_match())
                ui.on(f"sp_fck_{uid}", self._on_folder_checking)

                self._folder_container = ui.element("div").classes("w-full")
                with self._folder_container:
                    click_zone = (
                        ui.element("div")
                        .classes("w-full flex flex-col items-center justify-center cursor-pointer gap-2")
                        .props("role=button tabindex=0")
                        .style(
                            f"border:2px dashed {theme.PRIMARY}66; border-radius:14px; padding:20px;"
                            f"background:{theme.TINT_BLUE}66"
                        )
                    )
                    click_zone.on(
                        "click",
                        lambda: ui.run_javascript(
                            f"document.getElementById('{fid}').click()"
                        ),
                    )
                    with click_zone:
                        ui.icon("folder_open").classes("text-3xl").style(f"color:{theme.PRIMARY}")
                        ui.label("Klik om een map te kiezen").classes("text-base font-semibold")
                        ui.label(
                            "Alle CSV-bestanden met 'telbestand' in de naam worden gebruikt."
                        ).classes("text-sm text-center")
                self._folder_container.set_visibility(False)

            self._results_slot = ui.column().classes("w-full gap-1 mt-2")

            if self._format_preview:
                with ui.expansion("Hoe moet het bestand eruitzien?", icon="help").props(
                    "dense"
                ).classes("w-full"):
                    ui.html(_format_preview_html(self._format_preview)).classes("w-full")

    # --- Mode-switch -------------------------------------------------------

    def _switch_mode(self, folder_mode: bool) -> None:
        self._folder_mode = folder_mode
        self._file_upload_el.set_visibility(not folder_mode)
        self._folder_container.set_visibility(folder_mode)
        if self._hint_label:
            self._hint_label.set_visibility(not folder_mode)
        on, off = self._btn_files, self._btn_folder
        if folder_mode:
            on, off = off, on
        on.classes(add="is-on")
        off.classes(remove="is-on")
        if folder_mode:
            # Schrijf de huidige project_dir in een data-attribuut zodat de
            # JavaScript fetch-handler het kan ophalen zonder extra roundtrip.
            pd = json.dumps(self._project_dir_getter() or "")
            ui.run_javascript(
                f"var el=document.getElementById('{self._folder_input_id}');"
                f"if(el)el.dataset.pd={pd};"
            )

    # --- Folder-event-handlers (vanuit JavaScript via emitEvent) ----------

    def _on_folder_result(self, e) -> None:
        data = e.args
        filename = data.get("filename", "")
        result = FileCheckResult(
            filename=filename,
            status=FileStatus(data.get("status", "errors")),
            hard_errors=data.get("hard_errors", []),
            soft_errors=data.get("soft_errors", []),
            warnings=data.get("warnings", []),
            row_count=data.get("row_count"),
            actual_columns=data.get("actual_columns", []),
            missing_required=data.get("missing_required", []),
        )
        self._results[filename] = result
        self._refresh_results()
        self._on_change()

    def _on_folder_checking(self, e) -> None:
        filename = e.args.get("fn", "")
        self._results[filename] = FileCheckResult(
            filename=filename, status=FileStatus.CHECKING
        )
        self._refresh_results()

    def _on_folder_no_match(self) -> None:
        ui.notify(
            "Geen telbestanden gevonden in de geselecteerde map. "
            "Controleer of de bestanden 'telbestand' in de naam hebben "
            "en als .csv zijn opgeslagen.",
            type="warning",
            position="top",
            close_button=True,
            timeout=6000,
        )

    # --- Bestandsupload-handler (async, via Quasar uploader) --------------

    async def _handle_upload(self, e) -> None:
        content = await e.file.read()
        await self._process_upload(e.file.name, content)

    async def _process_upload(self, filename: str, content: bytes) -> None:
        self._results[filename] = FileCheckResult(
            filename=filename, status=FileStatus.CHECKING
        )
        self._refresh_results()

        result = await asyncio.to_thread(
            self._validate_fn,
            self._project_dir_getter(),
            filename,
            content,
        )

        self._results[filename] = result
        self._refresh_results()
        self._on_change()

    # --- Delete-handler ----------------------------------------------------

    def _delete_file(self, filename: str) -> None:
        if self._delete_fn is not None:
            try:
                self._delete_fn(self._project_dir_getter(), filename)
            except OSError:
                pass
        # Notificeren vóórdat _refresh_results() de rij (en dus de slot van de
        # knop die deze handler triggerde) verwijdert — anders zoekt ui.notify()
        # naar een client via een al vernietigde slot en crasht de verbinding.
        short = filename if len(filename) <= 40 else filename[:37] + "…"
        ui.notify(f"'{short}' verwijderd", type="warning", position="top",
                  close_button=True, timeout=3000)
        self._results.pop(filename, None)
        self._refresh_results()
        self._on_change()

    # --- UI-rendering -------------------------------------------------------

    def _toggle_collapse(self) -> None:
        self._collapsed = not self._collapsed
        self._refresh_results()

    def _delete_all(self) -> None:
        filenames = list(self._results.keys())
        for filename in filenames:
            if self._delete_fn is not None:
                try:
                    self._delete_fn(self._project_dir_getter(), filename)
                except OSError:
                    pass
        # Zie toelichting in _delete_file: notify vóór _refresh_results(), want
        # dat verwijdert de slot van de "Verwijder alles"-knop die dit triggerde.
        n = len(filenames)
        ui.notify(
            f"{n} bestand{'en' if n != 1 else ''} verwijderd",
            type="warning", position="top", close_button=True, timeout=3000,
        )
        self._results.clear()
        self._refresh_results()
        self._on_change()

    def _refresh_results(self) -> None:
        self._results_slot.clear()
        count = len(self._results)
        if count == 0:
            return
        with self._results_slot:
            if count > self._COLLAPSE_THRESHOLD:
                self._render_summary_row()
                for result in self._results.values():
                    # In ingeklapte staat: alleen fouten en waarschuwingen tonen.
                    if not self._collapsed or result.status in (
                        FileStatus.ERRORS, FileStatus.WARNINGS
                    ):
                        self._render_file_row(result)
            else:
                with ui.row().classes("w-full justify-end"):
                    (
                        ui.button("Verwijder alles", icon="delete",
                                  on_click=self._delete_all)
                        .props("flat dense color=grey-8")
                        .tooltip("Alle bestanden verwijderen")
                    )
                for result in self._results.values():
                    self._render_file_row(result)

    def _render_summary_row(self) -> None:
        """Compacte samenvattingsbalk met inklapknop voor grote bestandslijsten."""
        total = len(self._results)
        valid = self.valid_count
        n_err = sum(1 for r in self._results.values() if r.status == FileStatus.ERRORS)
        n_warn = sum(1 for r in self._results.values() if r.status == FileStatus.WARNINGS)
        n_checking = sum(
            1 for r in self._results.values() if r.status == FileStatus.CHECKING
        )

        if n_err:
            icon_n, color = "error", theme.NEGATIVE
            msg = f"{n_err} met fouten, {valid} geldig"
        elif n_warn:
            icon_n, color = "warning", theme.INK
            msg = f"{n_warn} met opmerkingen, {valid - n_warn} zonder"
        elif n_checking:
            icon_n, color = "hourglass_top", theme.INFO
            msg = f"{valid} van {total} geldig · {n_checking} laden…"
        else:
            icon_n, color = "check_circle", theme.POSITIVE
            msg = f"{total} bestand{'en' if total != 1 else ''} geldig"

        btn_label = "Inklappen" if not self._collapsed else f"Toon alle ({total})"
        btn_icon = "expand_less" if not self._collapsed else "expand_more"

        with ui.row().classes("w-full items-center justify-between gap-2 py-0.5"):
            with ui.row().classes("items-center gap-2 no-wrap"):
                ui.icon(icon_n).classes("text-base flex-none").style(f"color: {color}")
                ui.label(msg).classes("text-sm font-medium")
            with ui.row().classes("items-center gap-1 no-wrap flex-none"):
                if self._delete_fn is not None:
                    (
                        ui.button("Verwijder alles", icon="delete",
                                  on_click=self._delete_all)
                        .props("flat dense color=grey-8")
                        .tooltip("Alle bestanden verwijderen")
                    )
                ui.button(
                    btn_label,
                    icon=btn_icon,
                    on_click=self._toggle_collapse,
                ).props("flat dense color=grey-8")

        # Subtiele scheidingslijn vóór de bestandsrijen als die zichtbaar zijn.
        n_visible = (
            sum(
                1 for r in self._results.values()
                if r.status in (FileStatus.ERRORS, FileStatus.WARNINGS)
            )
            if self._collapsed else total
        )
        if n_visible:
            ui.separator().classes("my-0.5 opacity-40")

    def _render_file_row(self, result: FileCheckResult) -> None:
        icon_name, color, status_text = _STATUS_VISUAL.get(
            result.status, ("radio_button_unchecked", theme.MUTED, ""),
        )
        is_checking = result.status == FileStatus.CHECKING

        with ui.column().classes("w-full gap-0"):
            with ui.row().classes("w-full items-center gap-2 no-wrap py-1"):
                if is_checking:
                    ui.spinner(size="xs").style(f"color: {color}")
                else:
                    ui.icon(icon_name).style(f"color: {color}").classes("text-base flex-none")
                ui.label(result.filename).classes("text-sm font-mono grow truncate")
                meta_parts = [status_text]
                if result.row_count is not None:
                    meta_parts.append(f"{result.row_count:,} rijen".replace(",", "."))
                ui.label(" · ".join(meta_parts)).classes("text-xs flex-none")
                if self._delete_fn is not None and not is_checking:
                    (
                        ui.button(
                            icon="delete_outline",
                            on_click=lambda fn=result.filename: self._delete_file(fn),
                        )
                        .props('flat dense round color=grey-8 aria-label="Verwijderen"')
                        .tooltip("Verwijderen")
                    )

            if result.hard_errors or result.soft_errors:
                with ui.column().classes("ml-6 gap-0.5 mb-1"):
                    for msg in result.hard_errors + result.soft_errors:
                        with ui.row().classes("items-start gap-1 no-wrap"):
                            ui.icon("chevron_right").classes("text-xs flex-none mt-0.5")
                            ui.label(msg).classes("text-sm leading-snug")

            if result.warnings:
                with ui.column().classes("ml-6 gap-0.5 mb-1"):
                    for msg in result.warnings:
                        with ui.row().classes("items-start gap-1 no-wrap"):
                            ui.icon("chevron_right").classes("text-xs flex-none mt-0.5")
                            ui.label(msg).classes("text-sm leading-snug")


# ---------------------------------------------------------------------------
# Kolom-mapper component
# ---------------------------------------------------------------------------

_TEL_REQUIRED = [
    "Studiejaar", "Isatcode", "Aantal", "meercode_V",
    "Status", "Herinschrijving", "Hogerejaars", "Herkomst",
]
_OKT_REQUIRED = [
    "Collegejaar", "Isatcode", "Aantal eerstejaars croho",
    "EER-NL-nietEER", "Examentype code", "Aantal Hoofdinschrijvingen",
]


def _build_column_mapper(
    *,
    title: str,
    required_columns: list[str],
    actual_columns: list[str],
    current_map: dict[str, str],
    on_apply: Callable[[dict[str, str]], None],
) -> None:
    """Rendert een kolomnamen-koppelingskaart op de huidige UI-locatie.

    Args:
        title: Bestandstype-label ("Telbestanden" / "Oktober-bestand").
        required_columns: Canonieke namen die de pipeline verwacht.
        actual_columns: Namen die daadwerkelijk in het bestand staan.
        current_map: Huidige canonical→institution mapping uit configuration.json.
        on_apply: Callback die de nieuwe mapping ontvangt bij opslaan.
    """
    actual_set = set(actual_columns)
    actual_lower = {c.lower(): c for c in actual_columns}
    selects: dict[str, ui.select] = {}

    # Bepaal welke canonieke kolommen ontbreken (na huidige mapping)
    missing_canonical = [
        c for c in required_columns
        if current_map.get(c, c) not in actual_set
    ]

    if not missing_canonical:
        return  # alles al gekoppeld — mapper niet tonen

    with (
        ui.card()
        .classes("w-full")
        .style(f"border: 0; background: {theme.TINT_YELLOW};")
    ):
        # ── Header ─────────────────────────────────────────────────────────
        with ui.row().classes("items-center gap-2 mb-1"):
            ui.icon("warning").classes("text-xl")
            ui.label(f"{title}: koppel de kolomnamen").classes("font-semibold text-sm")
        ui.label(
            "Deze kolommen staan niet in je bestand. Kies per kolom hoe hij in jouw "
            "bestand heet. Het project onthoudt je keuze."
        ).classes("text-sm mb-3")

        # ── Mapping-rijen ───────────────────────────────────────────────────
        options_with_empty = ["niet aanwezig"] + sorted(actual_columns)

        for canonical in missing_canonical:
            institution = current_map.get(canonical, canonical)
            # Auto-selecteer: exacte match → case-insensitive match → leeg
            if institution in actual_set:
                default_val = institution
            elif canonical.lower() in actual_lower:
                default_val = actual_lower[canonical.lower()]
            else:
                default_val = "niet aanwezig"

            with ui.row().classes("items-center gap-3 w-full py-1"):
                # Canonieke naam (verwacht)
                with ui.column().classes("gap-0 flex-none").style("min-width:180px"):
                    ui.label(canonical).classes("text-sm font-mono font-medium")
                    ui.label("verwacht").classes("text-xs").style(f"color:{theme.MUTED}")

                ui.icon("arrow_forward").classes(
                    "text-base flex-none"
                )

                # Dropdown met actuele kolomnamen
                sel = (
                    ui.select(
                        options=options_with_empty,
                        value=default_val,
                        label="Jouw kolomnaam",
                    )
                    .props("dense outlined")
                    .classes("grow")
                )
                selects[canonical] = sel

        # ── Toepassen-knop ──────────────────────────────────────────────────
        ui.space().classes("h-1")

        async def _do_apply() -> None:
            apply_btn.props("loading disabled")
            try:
                new_map = dict(current_map)  # start vanuit bestaande mapping
                for canon, sel in selects.items():
                    val = sel.value
                    if val and val != "niet aanwezig":
                        new_map[canon] = val
                    else:
                        new_map[canon] = canon  # reset naar identity
                result = on_apply(new_map)
                if asyncio.iscoroutine(result):
                    await result
            finally:
                # on_apply herbouwt bij succes de hele mapper (en dus deze knop);
                # dan is er niets meer om de loading-state van te resetten.
                if not apply_btn.is_deleted:
                    apply_btn.props(remove="loading disabled")

        with ui.row().classes("items-center gap-2 mt-1"):
            apply_btn = ui.button(
                "Toepassen en opnieuw controleren",
                icon="check_circle",
                on_click=_do_apply,
            ).props("unelevated color=accent no-caps")


# ---------------------------------------------------------------------------
# Wizard
# ---------------------------------------------------------------------------

class _WizardView:
    """Houdt de wizard-state en rendert de stappen."""

    def __init__(self, *, locked_folder: bool = False) -> None:
        # locked_folder: er bestaat al een project. De map kiezen/aanmaken kan
        # dan niet meer (eerst het project sluiten), maar bestanden uploaden
        # blijft gewoon mogelijk: we starten direct bij die stap.
        self._locked_folder = locked_folder
        self._hosted_root: str | None = STATE.root if hosting.is_hosted() else None
        if locked_folder and STATE.project_dir:
            self._project_dir = STATE.project_dir
        elif self._hosted_root is not None:
            # Gehost (#350): altijd in de eigen opslagplek van de gebruiker.
            self._project_dir = hosting.new_project_dir(self._hosted_root)
        else:
            stamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
            # Default buiten de studentprognose-projectmap: in de home-map van de
            # gebruiker (bv. /home/gebruiker/tmp/studentprognose20260731170615).
            self._project_dir = os.path.join(
                os.path.expanduser("~"), "tmp", f"studentprognose{stamp}"
            )
        # De serverbestandskiezer bestaat alleen lokaal: gehost zou hij de
        # mappen van de server tonen in plaats van die van de gebruiker.
        self._picker = (
            None
            if self._hosted_root is not None
            else DirectoryPicker(on_select=self._on_dir_selected)
        )
        self._build()

    def _build(self) -> None:
        if self._locked_folder:
            # Vergrendelde map + directe upload-stap: geen map-kiezen/aanmaken.
            self._render_locked_header()
            with ui.stepper().props("vertical").classes("w-full") as self._stepper:
                self._build_step3()
            # Laad reeds aanwezige bestanden zodra de UI gerenderd is.
            run_once_connected(self._load_existing)
        else:
            with ui.stepper().props("vertical").classes("w-full") as self._stepper:
                self._build_step1()
                self._build_step2()
                self._build_step3()

    def _render_locked_header(self) -> None:
        """Toon welk project open is."""
        project_name = os.path.basename(self._project_dir or "")
        # Gehost: geen serverpaden tonen, alleen de projectnaam.
        path = "" if self._hosted_root is not None else (self._project_dir or "")
        with ui.card().classes("w-full mb-3"):
            with ui.row().classes("w-full items-center gap-4 no-wrap"):
                with ui.element("div").classes("sp-tile").style(
                    f"background:{theme.NPULS_YELLOW}; color:{theme.PRIMARY}"
                ):
                    ui.icon("folder_open")
                with ui.column().classes("gap-0 min-w-0 grow"):
                    ui.label(
                        "Demoproject met voorbeelddata" if STATE.is_demo else project_name
                    ).classes("text-base font-semibold w-full truncate")
                    if path:
                        ui.label(path).classes("text-xs font-mono break-all")
                    ui.label(
                        "Wil je een ander project? Sluit dit project dan eerst, rechtsboven."
                    ).classes("text-sm").style(f"color:{theme.MUTED}")

    # ── Stap 1: map kiezen ──────────────────────────────────────────────────

    def _build_step1(self) -> None:
        if self._hosted_root is not None:
            self._build_step1_hosted()
            return
        with ui.step("Projectmap kiezen"):
            ui.label(
                "Kies de map waarin het project wordt aangemaakt. "
                "Een bestaande configuratie wordt niet overschreven."
            ).classes("text-sm").style(f"color:{theme.MUTED}")
            with ui.row().classes("w-full items-center gap-2 no-wrap"):
                self._path_input = (
                    ui.input("Projectmap", value=self._project_dir)
                    .props("outlined dense")
                    .classes("grow")
                )
                ui.button(
                    "Bladeren",
                    icon="folder_open",
                    on_click=lambda: self._picker.open(self._path_input.value),
                ).props("outline")
            with ui.stepper_navigation():
                ui.button("Volgende", on_click=self._goto_create)

    #: Waarde in de projectkeuze (gehost) voor "maak een nieuw project".
    _NEW_PROJECT = "__nieuw__"

    def _build_step1_hosted(self) -> None:
        """Stap 1 in de gehoste versie: nieuw project of een eigen bestaand project."""
        assert self._hosted_root is not None
        options = {
            self._NEW_PROJECT: f"Nieuw project ({os.path.basename(self._project_dir)})"
        }
        for path in hosting.list_projects(self._hosted_root):
            stamp = datetime.datetime.fromtimestamp(os.path.getmtime(path))
            options[path] = f"{os.path.basename(path)} (gewijzigd {stamp:%d-%m-%Y %H:%M})"
        with ui.step("Project kiezen"):
            ui.label(
                "Je project komt in je eigen opslagplek op de server; alleen jij "
                "kunt erbij. Kies een nieuw project, of ga verder met een eerder "
                "project van jezelf."
            ).classes("text-sm").style(f"color:{theme.MUTED}")
            self._project_select = (
                ui.select(options, value=self._NEW_PROJECT, label="Project")
                .props("outlined dense")
                .classes("w-full")
            )
            ui.label(
                "Projecten die je een tijd niet gebruikt, worden na "
                f"{hosting.get_config().retention_days} dagen automatisch verwijderd."
            ).classes("text-xs").style(f"color:{theme.MUTED}")
            with ui.stepper_navigation():
                ui.button("Volgende", on_click=self._goto_create)

    def _chosen_project_dir(self) -> str:
        """De projectmap uit stap 1 (lokaal: het invoerveld; gehost: de keuzelijst)."""
        if self._hosted_root is None:
            return os.path.abspath(self._path_input.value.strip())
        choice = self._project_select.value
        if choice == self._NEW_PROJECT or not isinstance(choice, str):
            return hosting.new_project_dir(self._hosted_root)
        if not hosting.is_within(choice, self._hosted_root):
            raise PermissionError("Deze projectmap ligt buiten je eigen opslagplek.")
        return choice

    # ── Stap 2: aanmaken ────────────────────────────────────────────────────

    def _build_step2(self) -> None:
        with ui.step("Aanmaken"):
            self._conflict_slot = ui.column().classes("w-full")
            self._confirm_path = ui.label().classes("text-sm font-mono mb-2 break-all")
            with ui.row().classes("items-center gap-4 flex-wrap"):
                self._demo_checkbox = ui.checkbox(
                    "Begin met voorbeelddata (8 MB)",
                    value=False,
                )
            self._demo_progress = ui.linear_progress(value=0.0, show_value=False)
            self._demo_progress.set_visibility(False)
            # Geen log/statusbadge: de wizard toont zelf voortgang (demo-balk)
            # en resultaat (_create_feedback / foutbanner).
            self._panel = ProcessPanel(show_log=False, show_status=False)
            with ui.stepper_navigation():
                ui.button("Terug", on_click=self._stepper.previous).props("flat")
                self._create_btn = ui.button(
                    "Project aanmaken",
                    icon="add",
                    on_click=self._create_project,
                )
            self._create_feedback = ui.column().classes("mt-2 w-full")

    # ── Stap 3: data uploaden ───────────────────────────────────────────────

    def _build_step3(self) -> None:
        with ui.step("Data uploaden"):
            ui.label(
                "Het model heeft twee soorten bestanden nodig: de aanmeldingen per week, en "
                "hoeveel studenten er uiteindelijk kwamen."
            ).classes("text-sm mb-3").style(f"color:{theme.MUTED}")

            # ── Upload-zones ───────────────────────────────────────────────
            self._tel_wrapper = ui.column().classes("w-full gap-3")
            with self._tel_wrapper:
                self._zone_tel = _UploadZone(
                    title="Telbestanden",
                    description="Wekelijkse exports met vooraanmeldingen (één CSV per week).",
                    hint="Bijvoorbeeld telbestandY2024W10.csv",
                    icon="insights",
                    required=True,
                    accept=".csv",
                    multiple=True,
                    project_dir_getter=lambda: self._project_dir,
                    validate_fn=save_and_validate_telbestand,
                    on_change=self._on_tel_change,
                    delete_fn=delete_telbestand,
                    format_preview=_TEL_PREVIEW,
                    source=_TEL_SOURCE,
                    allow_folder_mode=True,
                )
                self._tel_mapper_slot = ui.column().classes("w-full")
                self._coverage_slot = ui.column().classes("w-full")

            ui.space().classes("h-3")

            self._zone_okt = _UploadZone(
                title="Oktober-bestand",
                description="Werkelijke inschrijvingen per opleiding, peildatum 1 oktober.",
                hint="Elke naam mag; het bestand heet daarna oktober_bestand.xlsx",
                icon="calendar_month",
                required=True,
                accept=".xlsx",
                multiple=False,
                project_dir_getter=lambda: self._project_dir,
                validate_fn=save_and_validate_oktober,
                on_change=self._on_okt_change,
                delete_fn=delete_oktober,
                format_preview=_OKT_PREVIEW,
                source=_OKT_SOURCE,
            )
            self._okt_mapper_slot = ui.column().classes("w-full")

            ui.space().classes("h-4")

            # ── Overlap-visualisatie (tel vs. oktober) ─────────────────────
            self._overlap_slot = ui.column().classes("w-full gap-0")

            # ── Statuskaart ────────────────────────────────────────────────
            self._summary_card = ui.card().classes("w-full gap-1")

            with ui.stepper_navigation():
                if not self._locked_folder:
                    ui.button("Terug", on_click=self._stepper.previous).props("flat")
                self._proceed_btn = ui.button(
                    "Naar configuratie",
                    icon="arrow_forward",
                    on_click=lambda: ui.navigate.to("/config"),
                ).props("unelevated")

            self._refresh_summary()

    # ── Telbestand-dekking ───────────────────────────────────────────────────

    def _on_tel_change(self) -> None:
        self._refresh_tel_mapper()
        self._refresh_coverage()
        self._refresh_summary()
        self._refresh_overlap()

    def _on_okt_change(self) -> None:
        self._refresh_okt_mapper()
        self._refresh_summary()
        self._refresh_overlap()

    # ── Kolom-mapper ────────────────────────────────────────────────────────

    def _refresh_tel_mapper(self) -> None:
        """Toon de kolom-mapper als telbestanden ontbrekende kolommen hebben."""
        self._tel_mapper_slot.clear()
        results = list(self._zone_tel._results.values())
        missing = {c for r in results for c in r.missing_required}
        if not missing:
            return
        actual = sorted({c for r in results for c in r.actual_columns})
        if not actual:
            return
        current_map = load_project_col_map(self._project_dir, "telbestand")
        with self._tel_mapper_slot:
            _build_column_mapper(
                title="Telbestanden",
                required_columns=_TEL_REQUIRED,
                actual_columns=actual,
                current_map=current_map,
                on_apply=self._apply_tel_mapping,
            )

    def _refresh_okt_mapper(self) -> None:
        """Toon de kolom-mapper als het oktober-bestand ontbrekende kolommen heeft."""
        self._okt_mapper_slot.clear()
        results = list(self._zone_okt._results.values())
        missing = {c for r in results for c in r.missing_required}
        if not missing:
            return
        actual = sorted({c for r in results for c in r.actual_columns})
        if not actual:
            return
        current_map = load_project_col_map(self._project_dir, "oktober")
        with self._okt_mapper_slot:
            _build_column_mapper(
                title="Oktober-bestand",
                required_columns=_OKT_REQUIRED,
                actual_columns=actual,
                current_map=current_map,
                on_apply=self._apply_okt_mapping,
            )

    async def _apply_tel_mapping(self, mapping: dict[str, str]) -> None:
        """Sla telbestand-kolomkoppeling op en hervalideer alle telbestanden."""
        save_project_col_map(self._project_dir, "telbestand", mapping)
        for filename in list(self._zone_tel._results.keys()):
            result = await asyncio.to_thread(
                revalidate_telbestand, self._project_dir, filename
            )
            self._zone_tel.update_result(filename, result)
        # Notificeren vóórdat _refresh_tel_mapper() de knop (en diens slot) die
        # dit triggerde verwijdert — anders zoekt ui.notify() naar een client
        # via een al vernietigde slot en crasht de verbinding.
        ui.notify(
            "Opgeslagen. De bestanden zijn opnieuw gecontroleerd.",
            type="positive",
            position="top",
            timeout=3000,
        )
        self._refresh_tel_mapper()
        self._refresh_coverage()
        self._refresh_summary()
        self._refresh_overlap()

    async def _apply_okt_mapping(self, mapping: dict[str, str]) -> None:
        """Sla oktober-kolomkoppeling op en hervalideer het oktober-bestand."""
        save_project_col_map(self._project_dir, "oktober", mapping)
        result = await asyncio.to_thread(revalidate_oktober, self._project_dir)
        self._zone_okt.update_result("oktober_bestand.xlsx", result)
        # Zie toelichting in _apply_tel_mapping: notify vóór _refresh_okt_mapper().
        ui.notify(
            "Opgeslagen. Het oktober-bestand is opnieuw gecontroleerd.",
            type="positive",
            position="top",
            timeout=3000,
        )
        self._refresh_okt_mapper()
        self._refresh_summary()
        self._refresh_overlap()

    def _refresh_coverage(self) -> None:
        cov = compute_tel_coverage(self._zone_tel._results)
        self._coverage_slot.clear()
        if cov is not None:
            with self._coverage_slot:
                ui.html(_coverage_html(cov)).classes("w-full")

    def _refresh_overlap(self) -> None:
        """Toon overlap-visualisatie zodra zowel telbestanden als oktober geldig zijn."""
        self._overlap_slot.clear()
        cov = compute_tel_coverage(self._zone_tel._results)
        okt_result = next(iter(self._zone_okt._results.values()), None)
        info = compute_overlap(cov, okt_result)
        if info is not None:
            with self._overlap_slot:
                ui.html(_overlap_html(info)).classes("w-full")
                ui.space().classes("h-4")

    # ── Samenvattingskaart ───────────────────────────────────────────────────

    def _refresh_summary(self) -> None:
        """Toon welke bestanden er zijn, en geef de volgende stap pas vrij als alles er is."""
        tel, okt = self._zone_tel, self._zone_okt
        if tel.has_valid and tel.count > tel.valid_count:
            tel_detail = f"{tel.valid_count} van {tel.count} bestanden geldig"
        elif tel.has_valid:
            tel_detail = f"{tel.valid_count} {'bestand' if tel.valid_count == 1 else 'bestanden'}"
        else:
            tel_detail = "nog uploaden"
        ready = tel.has_valid and okt.has_valid

        self._summary_card.clear()
        with self._summary_card:
            ui.label("Alles compleet" if ready else "Nog nodig").classes("font-semibold")
            for label, ok, detail in (
                ("Telbestanden", tel.has_valid, tel_detail),
                ("Oktober-bestand", okt.has_valid, "aanwezig" if okt.has_valid else "nog uploaden"),
            ):
                with ui.row().classes("items-center gap-2 no-wrap"):
                    ui.icon("check_circle" if ok else "radio_button_unchecked").classes(
                        "text-base flex-none"
                    ).style(f"color:{theme.POSITIVE if ok else theme.SUBTLE}")
                    ui.label(f"{label}: {detail}").classes("text-sm")
        self._proceed_btn.set_enabled(ready)

    # ── Stap-overgangen ─────────────────────────────────────────────────────

    def _goto_create(self) -> None:
        self._project_dir = self._chosen_project_dir()
        self._confirm_path.set_text(
            os.path.basename(self._project_dir)
            if self._hosted_root is not None
            else self._project_dir
        )

        self._conflict_slot.clear()
        if os.path.isfile(
            os.path.join(self._project_dir, "configuration", "configuration.json")
        ):
            with self._conflict_slot:
                info_banner(
                    "In deze map staat al een project. Dat blijft zoals het is; er wordt "
                    "niets overschreven."
                )

        self._stepper.next()

    def _on_dir_selected(self, path: str) -> None:
        self._path_input.set_value(path)

    # ── Project aanmaken ────────────────────────────────────────────────────

    async def _create_project(self) -> None:
        self._create_btn.props("loading")
        self._create_feedback.clear()
        try:
            os.makedirs(self._project_dir, exist_ok=True)
            returncode = await self._panel.run(["init"], cwd=self._project_dir)

            if returncode == 0:
                with self._create_feedback:
                    with ui.row().classes("items-center gap-2 mb-1"):
                        ui.icon("check_circle").style(f"color: {theme.POSITIVE}")
                        ui.label("Project aangemaakt").classes("text-sm font-medium")

            if returncode == 0 and self._demo_checkbox.value:
                await self._download_demodata()

            if returncode == 0:
                STATE.project_dir = self._project_dir
                # Keuze over foutmeldingen (gevraagd bij de start) overnemen (#336).
                from gui.components.consent import sync_active_project

                sync_active_project()
                await self._goto_upload_step()
        finally:
            self._create_btn.props(remove="loading")

    async def _goto_upload_step(self) -> None:
        self._stepper.next()
        await self._load_existing()

    async def _load_existing(self) -> None:
        """Laad reeds aanwezige inputbestanden in de upload-zones en ververs.

        Gedeeld door de aanmaak-flow (na ``init``) en de vergrendelde modus
        (bestaand project), zodat eerder geüploade bestanden meteen zichtbaar
        zijn.
        """
        existing = await asyncio.to_thread(scan_existing_files, self._project_dir)
        self._zone_tel.load_existing(existing["telbestanden"])
        self._zone_okt.load_existing(existing["oktober"])
        self._refresh_tel_mapper()
        self._refresh_okt_mapper()
        self._refresh_coverage()
        self._refresh_summary()
        self._refresh_overlap()

    async def _download_demodata(self) -> None:
        dest = os.path.join(self._project_dir, "data", "input_raw")
        self._demo_progress.set_visibility(True)
        holder: dict = {"value": 0.0}
        timer = ui.timer(
            0.1,
            lambda: self._demo_progress.set_value(max(holder["value"], 0.0)),
        )

        def _work() -> None:
            demodata.obtain_demo_data(
                dest, progress_cb=lambda f: holder.__setitem__("value", f)
            )

        try:
            await asyncio.to_thread(_work)
            self._demo_progress.set_value(1.0)
            with self._create_feedback:
                info_banner("De voorbeelddata staat klaar.")
        except Exception as exc:  # noqa: BLE001
            with self._create_feedback:
                error_banner(
                    "De voorbeelddata kon niet worden gedownload.",
                    "Controleer je internetverbinding. Het project is wel "
                    "aangemaakt: upload hieronder je eigen bestanden, of sluit het "
                    f"project en probeer het opnieuw. Details: {exc}",
                )
        finally:
            timer.cancel()
