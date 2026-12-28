"""Design-tokens voor de GUI — CEDA/Npuls-huisstijl.

Eén bron van waarheid voor kleuren, statussen en grafiekpaletten. De waarden
volgen de Npuls-huisstijl: blauw voor alles waar je op klikt, zwart alleen voor
tekst, en roze, oranje, geel en groen voor vlakken en grafieken. Wijzig kleuren hier, niet los in de pagina's. Zie
``gui/DESIGN.md`` voor de volledige stijlgids.
"""

# --- Huisstijl-kern (CEDA/Npuls) ---------------------------------------------
PRIMARY = "#3D68EC"  # npuls-blauw — primaire knoppen, actieve navigatie, links
ACCENT = "#3D68EC"  # zelfde blauw: oranje haalt als kleine tekst op wit te weinig contrast
HIGHLIGHT = "#DD784B"  # npuls-oranje — woordmerk en de werkelijke instroom in grafieken
SECONDARY = "#3D68EC"  # npuls-blauw

# Npuls-palet (secundaire kleuren).
NPULS_ORANGE = "#DD784B"
NPULS_BLUE = "#3D68EC"
NPULS_GREEN = "#00AF81"
NPULS_YELLOW = "#F4D74B"
NPULS_PINK = "#F4D9DC"

# Lichte tinten (secundair palet), voor vlakken achter tekst en iconen.
TINT_BLUE = "#D6E2FD"
TINT_GREEN = "#CCEEE6"
TINT_ORANGE = "#FFE4D8"
TINT_YELLOW = "#FCF5D4"
TINT_PINK = "#FAEAEA"

# --- Statuskleuren ------------------------------------------------------------
POSITIVE = "#00AF81"  # succes / lage fout (npuls-groen)
WARNING = "#E6A020"  # waarschuwing / matige fout (amber): iconen en vlakken
WARNING_TEXT = "#8A5A00"  # donker amber voor tekst (amber zelf is op wit niet leesbaar)
NEGATIVE = "#C0392B"  # fout / hoge fout (warm rood — Npuls kent geen rood)
INFO = "#3D68EC"  # bezig / neutrale info (npuls-blauw)

# --- Neutrale tinten ----------------------------------------------------------
DARK = "#000000"
DARK_PAGE = "#ffffff"
INK = "#1a1a1a"  # tekst op wit
MUTED = "#5C5C66"  # gedempte tekst
PAGE = "#F7F7F8"  # pagina-achtergrond achter de witte kaarten
LINE = "#E6E6EA"  # randen en scheidingslijnen

#: General Sans is het Npuls-lettertype; Plus Jakarta Sans de meegeleverde vervanger.
FONT_STACK = "'General Sans', 'Plus Jakarta Sans', system-ui, sans-serif"

# --- Grafiekpalet -------------------------------------------------------------
#: Kwalitatief kleurenreeks voor grafieken (Npuls-volgorde).
CHART_SEQUENCE = [NPULS_BLUE, NPULS_ORANGE, NPULS_GREEN, NPULS_YELLOW, "#7B4BF4"]

#: MAPE-kleurbuckets (laag → hoog fout): groen, oranje, rood.
MAPE_GOOD = NPULS_GREEN
MAPE_MEDIUM = NPULS_ORANGE
MAPE_BAD = NEGATIVE

#: Quasar-kleurmap die op ``ui.colors(...)`` wordt toegepast in de paginaschil.
QUASAR_COLORS = {
    "primary": PRIMARY,
    "secondary": SECONDARY,
    "accent": ACCENT,
    "positive": POSITIVE,
    "negative": NEGATIVE,
    "warning": WARNING,
    "info": INFO,
    "dark": DARK,
    "dark-page": DARK_PAGE,
}
