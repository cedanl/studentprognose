"""Globale opmaak van de GUI: lettertype, knoppen, kaarten en tabellen.

Eén stylesheet voor alle pagina's, toegepast door
:func:`gui.components.layout.page_shell`. Kleuren komen uit :mod:`gui.theme`. Het
lettertype staat in ``gui/assets/fonts`` zodat de GUI ook zonder internet klopt.
"""

from __future__ import annotations

from nicegui import ui

from gui import theme
from gui.components import icons

_CSS = f"""
@font-face {{
  font-family: 'Plus Jakarta Sans'; font-weight: 400 700; font-display: swap;
  src: url('/gui-assets/fonts/plus-jakarta-sans.woff2') format('woff2');
}}
body, .q-btn, .q-field, .q-table, .q-tooltip, .q-menu {{ font-family: {theme.FONT_STACK}; }}
body {{ background: {theme.PAGE}; color: {theme.INK}; -webkit-font-smoothing: antialiased; }}

.q-btn {{ text-transform: none; font-weight: 600; letter-spacing: 0; }}
.q-btn:not(.q-btn--round):not(.q-btn--dense) {{ border-radius: 999px; padding: 8px 20px; }}
.q-btn--dense:not(.q-btn--round) {{ border-radius: 999px; padding: 3px 12px; }}
.q-btn .q-icon {{ font-size: 1.35em; }}
.q-tab {{ text-transform: none; }}
.q-tab__label {{ font-weight: 600; }}
.q-badge {{ border-radius: 999px; padding: 3px 9px; font-weight: 600; }}
:focus-visible {{ outline: 2px solid {theme.NPULS_BLUE}; outline-offset: 2px; }}

.q-card {{ border-radius: 18px; box-shadow: none; border: 1px solid {theme.LINE}; }}
.q-dialog .q-card {{ box-shadow: 0 24px 64px rgba(20, 24, 60, .22); border: 0; }}
.nicegui-card {{ padding: 22px 24px; }}
.q-table__card {{ border: 0; box-shadow: none; border-radius: 0; }}
.q-table thead th {{ font-weight: 600; color: {theme.MUTED}; font-size: 12px; }}
.q-table tbody td {{ font-variant-numeric: tabular-nums; }}
.q-table tbody tr {{ cursor: default; }}
.sp-clickable tbody tr {{ cursor: pointer; }}
.sp-clickable tbody tr:hover td {{ background: {theme.TINT_BLUE}66; }}

/* Onderdelen van Quasar die anders uit de toon vallen. */
.q-btn__content {{ flex-wrap: nowrap; }}
.q-tab-panels {{ background: transparent; }}
.q-tab-panel {{ padding: 16px 0; }}
.q-stepper {{ border-radius: 18px; box-shadow: none; border: 1px solid {theme.LINE}; }}
.q-field--outlined .q-field__control {{ border-radius: 12px; background: #fff; }}
.q-field--outlined .q-field__control::before {{ border-color: {theme.SUBTLE}; }}
.q-page-sticky {{ z-index: 2000; }}
.q-expansion-item .q-item {{ padding-left: 0; padding-right: 0; }}
.q-expansion-item .q-item__section--avatar {{ min-width: 0; padding-right: 12px; }}
.q-expansion-item .q-item__label {{ font-weight: 600; }}
.q-expansion-item .q-item--dense .q-item__section--avatar > .q-icon {{ font-size: 18px; }}
.q-dialog__inner:focus-visible {{ outline: none; }}
.q-dialog__inner--right {{ padding: 0 !important; max-width: 100%; justify-content: flex-end; }}
.sp-panel > * {{ flex-shrink: 0; }}
.q-dialog__inner--right > div {{ max-height: 100vh !important; }}
.sp-seg.q-btn {{ color: {theme.MUTED} !important; background: {theme.SURFACE} !important; }}
.sp-seg.is-on.q-btn {{ color: #fff !important; background: {theme.PRIMARY} !important; }}
.q-uploader {{ border: 2px dashed {theme.PRIMARY}66 !important; border-radius: 14px; box-shadow: none; }}
.q-uploader__header {{ background: {theme.TINT_BLUE}66 !important; color: {theme.INK} !important; }}

.sp-num {{ font-variant-numeric: tabular-nums; letter-spacing: -.03em; }}
.sp-nav {{ width: 100%; }}
.sp-nav .q-btn {{ width: 100%; padding: 9px 14px !important; border-radius: 12px !important; font-weight: 500; }}
.sp-nav.is-active .q-btn {{ background: {theme.TINT_BLUE}; color: {theme.INK} !important; font-weight: 700; }}
.sp-nav.is-active .q-btn .q-icon:first-child {{ color: {theme.PRIMARY}; }}
.sp-nav .q-btn__content {{ flex-wrap: nowrap; }}
.sp-nav .q-btn .on-right {{ margin-left: auto; }}

/* Betrouwbaarheidslabel: stip + tekst, zodat kleur nooit de enige drager is. */
.sp-pill {{ display: inline-flex; align-items: center; gap: 6px; padding: 2px 10px 2px 8px;
  border-radius: 999px; font-size: 12px; font-weight: 600; color: {theme.INK}; white-space: nowrap; }}
.sp-pill::before {{ content: ''; width: 8px; height: 8px; border-radius: 50%; background: var(--dot); }}
.sp-pill.Groen, .sp-pill.positive {{ background: {theme.LABEL_COLORS["Groen"]}24; --dot: {theme.LABEL_COLORS["Groen"]}; }}
.sp-pill.Oranje, .sp-pill.warning {{ background: {theme.LABEL_COLORS["Oranje"]}2e; --dot: {theme.LABEL_COLORS["Oranje"]}; }}
.sp-pill.Rood, .sp-pill.negative {{ background: {theme.LABEL_COLORS["Rood"]}1f; --dot: {theme.LABEL_COLORS["Rood"]}; }}
.sp-pill.grey {{ background: {theme.SURFACE}; --dot: {theme.SUBTLE}; }}
.sp-pill.blue {{ background: {theme.TINT_BLUE}; --dot: {theme.PRIMARY}; }}

/* Meldingen: donkere tekst, want wit op geel, oranje of groen is slecht leesbaar. */
.q-notification.bg-warning, .q-notification.bg-negative, .q-notification.bg-positive,
.q-btn.bg-warning, .q-btn.bg-negative, .q-btn.bg-positive, .q-badge.bg-positive, .q-badge.bg-warning,
.q-badge.bg-negative {{ color: {theme.INK} !important; }}
.q-field--error .q-field__messages, .q-field__messages.text-negative {{ color: {theme.INK}; }}
.sp-error {{ display: flex; align-items: center; gap: 6px; font-size: 13px; font-weight: 600; }}
.sp-error::before {{ content: '!'; flex: none; width: 18px; height: 18px; border-radius: 50%;
  background: {theme.NEGATIVE}; color: #fff; display: inline-flex; align-items: center;
  justify-content: center; font-size: 12px; font-weight: 700; }}

.sp-fields {{ display: grid; width: 100%; gap: 18px 20px; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); }}
.sp-fields .q-field__bottom {{ padding: 6px 4px 0; line-height: 1.4; color: {theme.MUTED}; }}
.sp-fields .q-field--with-bottom {{ padding-bottom: 0; }}
.sp-fields .q-field__bottom--animated {{ position: static; transform: none; }}

/* Vlak met een icoon erin, zoals de tegels op npuls.nl. */
.sp-tile {{ width: 42px; height: 42px; border-radius: 12px; flex: none; display: flex;
  align-items: center; justify-content: center; font-size: 22px; }}

/* Fasen van een run. */
.sp-steps {{ display: flex; align-items: flex-start; width: 100%; padding: 4px 0 8px; }}
.sp-step {{ display: flex; flex-direction: column; align-items: center; gap: 6px; flex: none;
  width: 92px; font-size: 12px; line-height: 1.3; text-align: center; color: {theme.MUTED}; }}
.sp-step-dot {{ width: 28px; height: 28px; border-radius: 50%; display: flex; align-items: center;
  justify-content: center; font-weight: 700; background: {theme.SURFACE}; color: {theme.MUTED}; }}
.sp-step.is-done {{ color: {theme.INK}; }}
.sp-step.is-done .sp-step-dot {{ background: {theme.POSITIVE}; color: #000; }}
.sp-step.is-active {{ color: {theme.INK}; font-weight: 700; }}
.sp-step.is-active .sp-step-dot {{ background: {theme.PRIMARY}; color: #fff;
  animation: sp-pulse 1.6s ease-out infinite; }}
.sp-step-line {{ flex: 1; height: 2px; margin: 13px -26px 0; background: {theme.SURFACE}; }}
.sp-step-line.is-done {{ background: {theme.POSITIVE}; }}
@keyframes sp-pulse {{ 0% {{ box-shadow: 0 0 0 0 {theme.PRIMARY}80; }}
  65%, 100% {{ box-shadow: 0 0 0 8px {theme.PRIMARY}00; }} }}

/* Balk met de lopende run, op elke pagina. */
.sp-runbar .q-btn__content {{ white-space: nowrap; }}
.sp-runbar {{ position: sticky; top: 64px; z-index: 1500; width: 100%; background: {theme.TINT_BLUE};
  border-radius: 16px; padding: 10px 12px 10px 16px; }}

/* Link die eruitziet als een knop: opent een nieuw tabblad zonder pop-upblokkade. */
.sp-linkbtn {{ display: inline-flex; align-items: center; gap: 8px; align-self: flex-start;
  border: 1px solid {theme.PRIMARY}; color: {theme.PRIMARY}; border-radius: 999px; padding: 7px 18px;
  font-weight: 600; font-size: 14px; text-decoration: none; }}
.sp-linkbtn:hover {{ background: {theme.TINT_BLUE}66; }}

.nicegui-link:not(.no-underline):not(.sp-linkbtn) {{ color: {theme.INK}; }}
.sp-page {{ max-width: 1152px; }}
@media (min-width: 1700px) {{ .sp-page {{ max-width: 1440px; }} }}

/* Presenteren: alleen de inhoud, groter, voor een beamer. */
.sp-present-bar {{ display: none; }}
body.sp-present .q-header, body.sp-present .q-drawer, body.sp-present .q-drawer__backdrop,
body.sp-present .q-page-sticky {{ display: none !important; }}
body.sp-present .q-page-container {{ padding-left: 0 !important; padding-top: 0 !important; }}
body.sp-present .sp-page {{ zoom: 1.25; max-width: 1440px; padding-top: 28px; }}
body.sp-present .sp-present-bar {{ display: flex; position: fixed; right: 20px; bottom: 16px;
  z-index: 3000; gap: 4px; padding: 6px; background: #fff; border-radius: 999px;
  border: 1px solid {theme.LINE}; opacity: .35; transition: opacity .15s; }}
body.sp-present .sp-present-bar:hover, body.sp-present .sp-present-bar:focus-within {{ opacity: 1; }}

@media print {{
  .q-header, .q-drawer, .q-page-sticky, .sp-runbar, .sp-no-print, .nicegui-error-popup {{ display: none !important; }}
  .q-page-container {{ padding: 0 !important; }}
  body {{ background: #fff; }}
}}

@keyframes sp-rise {{ from {{ opacity: 0; transform: translateY(8px); }} to {{ opacity: 1; transform: none; }} }}
.sp-page > * {{ animation: sp-rise .35s ease-out backwards; }}
.sp-page > *:nth-child(2) {{ animation-delay: .05s; }}
.sp-page > *:nth-child(n+3) {{ animation-delay: .1s; }}
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ animation: none !important; transition: none !important; }}
}}
@media (max-width: 599px) {{
  .nicegui-card {{ padding: 16px; }}
  .sp-form-grid {{ grid-template-columns: minmax(0, 1fr) !important; }}
  .sp-present-btn {{ display: none !important; }}
  /* Alleen het icoon. Quasar zet 'display' vast met !important in een eerdere laag. */
  .sp-reset .q-btn__content > .block {{ position: absolute; clip-path: inset(50%); width: 1px; }}
  .sp-reset .q-btn__content > i {{ margin: 0; }}
  .sp-runbar {{ flex-wrap: wrap !important; }}
  .sp-runbar > .nicegui-column {{ flex: 1 1 60%; }}
  .q-stepper__step-inner {{ padding: 0 14px 20px !important; }}
  .q-table--dense td:first-child, .q-table--dense th:first-child {{ min-width: 150px; }}
  /* Op een telefoon telt de prognose; het examentype staat in de details. */
  .sp-programmes th:nth-child(3), .sp-programmes td:nth-child(3) {{ display: none; }}
  .sp-step {{ width: 40px; }}
  .sp-step:not(.is-active) span {{ display: none; }}
  .sp-step.is-active span {{ width: 84px; }}
  .sp-step-line {{ margin: 13px -4px 0; }}
  .sp-page {{ padding: 0 0 88px !important; }}
  .sp-banner {{ flex-wrap: wrap !important; }}
}}
"""


def apply() -> None:
    """Zet de huiskleuren en de globale opmaak op de huidige pagina."""
    ui.colors(**theme.QUASAR_COLORS)
    ui.add_css(_CSS)
    icons.add_assets()


def pill_html(label: str) -> str:
    """HTML van een betrouwbaarheidslabel (alleen voor vaste labels, geen invoer)."""
    return f'<span class="sp-pill {label}">{label}</span>'
