"""Interactieve schematische weergave van de voorspelsporen (inline SVG).

Eén SVG-schema in huisstijl. Elk spoor (CWF / cumulatief / individueel / beide) is
klikbaar en linkt door naar de uitgebreide methodologie-documentatie. Bedoeld om
inline gerenderd te worden (``ui.html``) zodat de animatie en links werken.
"""

from __future__ import annotations

#: Basis-URL van de methodologie-documentatie.
_DOCS = "https://cedanl.github.io/studentprognose/methodologie"

#: Per spoor de diepe-link naar de bijbehorende methodologiepagina.
DOC_CUMULATIEF = f"{_DOCS}/sarima/"
DOC_INDIVIDUEEL = f"{_DOCS}/individueel/"
DOC_BEIDE = f"{_DOCS}/ensemble/"
DOC_CWF = f"{_DOCS}/cwf/"

#: Algemene methodologie-link (gebruikt onder het schema).
DOCS = f"{_DOCS}/"


_BLUE, _GREEN, _ORANGE, _VIOLET = "#3D68EC", "#00AF81", "#DD784B", "#7B5CD6"
_INK, _MUTED = "#1a1a1a", "#5C5C66"


def _box(x: int, y: int, w: int, title: str, sub: str, color: str) -> str:
    """Eén stap: afgeronde kaart met titel en toelichting."""
    middle = x + w / 2
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="64" rx="14" fill="#fff" '
        f'stroke="{color}" stroke-width="1.6"/>'
        f'<text x="{middle}" y="{y + 28}" text-anchor="middle" font-size="15" '
        f'font-weight="700" fill="{_INK}">{title}</text>'
        f'<text x="{middle}" y="{y + 47}" text-anchor="middle" font-size="12.5" '
        f'fill="{_MUTED}">{sub}</text>'
    )


def _flow(path: str, color: str, seconds: float, *, dots: int = 3) -> str:
    """Verbinding met puntjes die erlangs lopen: de data die doorstroomt."""
    moving = "".join(
        f'<circle class="sp-dot" r="4.5" fill="{color}">'
        f'<animateMotion dur="{seconds}s" begin="{-seconds * k / dots:.2f}s" '
        f'repeatCount="indefinite" path="{path}"/></circle>'
        for k in range(dots)
    )
    return (
        f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-opacity=".35"/>{moving}'
    )


def flow_svg() -> str:
    """Geef het sporenschema als SVG: CWF als hoofdroute, de legacy-modi eronder.

    Een klik op een spoor opent de uitgebreide methodologie. Klassen zijn geprefixt
    met ``sp-`` om botsingen te voorkomen. Wie in het besturingssysteem minder
    beweging heeft ingesteld, ziet geen lopende puntjes.
    """
    return f"""
<svg width="100%" viewBox="0 0 1040 500" xmlns="http://www.w3.org/2000/svg"
     style="font-family:'General Sans','Plus Jakarta Sans',system-ui,sans-serif">
  <style>
    .sp-hz {{ cursor: pointer; }}
    .sp-hz text {{ text-decoration: none; }}
    .sp-band {{ transition: fill-opacity .15s; }}
    .sp-hz:hover .sp-band, .sp-hz:focus-visible .sp-band {{ fill-opacity: 1; }}
    @media (prefers-reduced-motion: reduce) {{ .sp-dot {{ display: none; }} }}
  </style>

  <a class="sp-hz" href="{DOC_CWF}" target="_blank" rel="noopener">
    <rect class="sp-band" x="0" y="0" width="1040" height="184" rx="24" fill="#D6E2FD" fill-opacity=".7"/>
    <text x="28" y="40" font-size="19" font-weight="700" fill="{_INK}">CWF-model</text>
    <rect x="142" y="21" width="104" height="26" rx="13" fill="{_BLUE}"/>
    <text x="194" y="39" text-anchor="middle" font-size="13" font-weight="700" fill="#fff">aanbevolen</text>
    <text x="28" y="164" font-size="13" fill="{_INK}">Hoe verder in het seizoen, hoe zwaarder de aanmeldingen van nu tellen en hoe lichter de instroom van vorig jaar.</text>
    {_flow("M208 108 H262", _BLUE, 1.8, dots=2)}
    {_flow("M452 108 H506", _BLUE, 1.8, dots=2)}
    {_flow("M716 108 H790", _BLUE, 1.8, dots=2)}
    {_box(28, 76, 180, "Aanmeldingen", "van deze week", _BLUE)}
    {_box(262, 76, 190, "Ratio en vulgraad", "uit eerdere jaren", _BLUE)}
    {_box(506, 76, 210, "Weging", "met de instroom van vorig jaar", _BLUE)}
    <rect x="790" y="66" width="222" height="84" rx="16" fill="{_BLUE}"/>
    <text x="901" y="101" text-anchor="middle" font-size="16" font-weight="700" fill="#fff">Prognose met marge</text>
    <text x="901" y="124" text-anchor="middle" font-size="13" fill="#fff">en label Groen, Oranje of Rood</text>
  </a>

  <text x="4" y="226" font-size="15" font-weight="700" fill="{_INK}">Legacy-modi</text>
  <text x="104" y="226" font-size="13" fill="{_MUTED}">om met eerdere prognoses te vergelijken</text>

  <a class="sp-hz" href="{DOC_CUMULATIEF}" target="_blank" rel="noopener">
    <rect class="sp-band" x="0" y="244" width="690" height="120" rx="24" fill="#F1F1F4" fill-opacity=".7"/>
    <text x="28" y="272" font-size="14" font-weight="700" fill="{_INK}">Cumulatief</text>
    {_flow("M208 318 H262", _GREEN, 2.4, dots=1)}
    {_flow("M432 318 H486", _GREEN, 2.4, dots=1)}
    {_box(28, 286, 180, "Aanmeldcurve", "per week", _GREEN)}
    {_box(262, 286, 170, "SARIMA", "tijdreeks", _GREEN)}
    {_box(486, 286, 170, "XGBoost", "regressie", _GREEN)}
  </a>
  <a class="sp-hz" href="{DOC_INDIVIDUEEL}" target="_blank" rel="noopener">
    <rect class="sp-band" x="0" y="378" width="690" height="120" rx="24" fill="#F1F1F4" fill-opacity=".7"/>
    <text x="28" y="406" font-size="14" font-weight="700" fill="{_INK}">Individueel</text>
    {_flow("M208 452 H262", _VIOLET, 2.4, dots=1)}
    {_box(28, 420, 180, "Aanmeldingen", "per persoon", _VIOLET)}
    {_box(262, 420, 394, "Classifier", "kans op inschrijving, opgeteld per opleiding", _VIOLET)}
  </a>
  {_flow("M656 318 C740 318 730 366 806 366", _GREEN, 3, dots=2)}
  {_flow("M656 452 C740 452 730 386 806 386", _VIOLET, 3, dots=2)}
  <a class="sp-hz" href="{DOC_BEIDE}" target="_blank" rel="noopener">
    {_box(806, 344, 206, "Beide", "gewogen gemiddelde", _ORANGE)}
  </a>
</svg>
"""
