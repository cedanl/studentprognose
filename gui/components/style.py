"""Globale opmaak van de GUI: lettertype, knoppen, kaarten en tabellen.

Eén stylesheet voor alle pagina's, toegepast door
:func:`gui.components.layout.page_shell`. Kleuren komen uit :mod:`gui.theme`. Het
lettertype staat in ``gui/assets/fonts`` zodat de GUI ook zonder internet klopt.
"""

from __future__ import annotations

from nicegui import ui

from gui import theme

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
.q-field--outlined .q-field__control::before {{ border-color: #c9c9d1; }}
.q-page-sticky {{ z-index: 2000; }}
.q-expansion-item .q-item {{ padding-left: 0; padding-right: 0; }}
.q-expansion-item .q-item__section--avatar {{ min-width: 0; padding-right: 12px; }}
.q-expansion-item .q-item__label {{ font-weight: 600; }}
.q-dialog__inner:focus-visible {{ outline: none; }}
.q-dialog__inner--right {{ padding: 0 !important; max-width: 100%; }}
.q-dialog__inner--right > div {{ max-height: 100vh !important; }}
.sp-seg.q-btn {{ color: {theme.MUTED} !important; background: #ececee !important; }}
.sp-seg.is-on.q-btn {{ color: #fff !important; background: {theme.PRIMARY} !important; }}
.q-uploader {{ border: 2px dashed #b9c6f5 !important; border-radius: 14px; box-shadow: none; }}
.q-uploader__header {{ background: {theme.TINT_BLUE}66 !important; color: {theme.INK} !important; }}

.sp-num {{ font-variant-numeric: tabular-nums; letter-spacing: -.03em; }}
.sp-nav {{ width: 100%; }}
.sp-nav .q-btn {{ width: 100%; padding: 9px 14px !important; border-radius: 12px !important; font-weight: 500; }}
.sp-nav.is-active .q-btn {{ background: {theme.TINT_BLUE}; font-weight: 700; }}
.sp-nav .q-btn__content {{ flex-wrap: nowrap; }}
.sp-nav .q-btn .on-right {{ margin-left: auto; }}

/* Betrouwbaarheidslabel: stip + tekst, zodat kleur nooit de enige drager is. */
.sp-pill {{ display: inline-flex; align-items: center; gap: 6px; padding: 2px 10px 2px 8px;
  border-radius: 999px; font-size: 12px; font-weight: 600; color: {theme.INK}; white-space: nowrap; }}
.sp-pill::before {{ content: ''; width: 8px; height: 8px; border-radius: 50%; background: var(--dot); }}
.sp-pill.Groen, .sp-pill.positive {{ background: {theme.POSITIVE}24; --dot: {theme.POSITIVE}; }}
.sp-pill.Oranje, .sp-pill.warning {{ background: {theme.WARNING}2e; --dot: {theme.WARNING}; }}
.sp-pill.Rood, .sp-pill.negative {{ background: {theme.NEGATIVE}1f; --dot: {theme.NEGATIVE}; }}
.sp-pill.grey {{ background: #ececee; --dot: #9a9aa2; }}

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
  .sp-reset .q-btn__content > .block {{ font-size: 0; }}
  .sp-page {{ padding: 0 0 88px !important; }}
  .sp-banner {{ flex-wrap: wrap !important; }}
}}
"""


def apply() -> None:
    """Zet de huiskleuren en de globale opmaak op de huidige pagina."""
    ui.colors(**theme.QUASAR_COLORS)
    ui.add_css(_CSS)


def pill_html(label: str) -> str:
    """HTML van een betrouwbaarheidslabel (alleen voor vaste labels, geen invoer)."""
    return f'<span class="sp-pill {label}">{label}</span>'
