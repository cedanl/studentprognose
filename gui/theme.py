"""Design-tokens voor de GUI — CEDA/Npuls-huisstijl.

Eén bron van waarheid voor kleuren en statussen. De waarden volgen de
Npuls-huisstijl: blauw voor alles waar je op klikt, zwart alleen voor tekst, en
roze, oranje, geel en groen voor vlakken en grafieken. Npuls kent geen rood: een
fout is oranje. Het enige rood in de GUI is het betrouwbaarheidslabel *Rood*.
Wijzig kleuren hier, niet los in de pagina's. Zie ``gui/DESIGN.md``.
"""

# --- Npuls-palet ---------------------------------------------------------------
NPULS_BLUE = "#3D68EC"
NPULS_ORANGE = "#DD784B"
NPULS_GREEN = "#00AF81"
NPULS_YELLOW = "#F4D74B"
NPULS_PINK = "#F4D9DC"

# Lichte tinten, voor vlakken achter tekst en iconen.
TINT_BLUE = "#D6E2FD"
TINT_GREEN = "#CCEEE6"
TINT_ORANGE = "#FFE4D8"
TINT_YELLOW = "#FCF5D4"
TINT_PINK = "#FAEAEA"

# --- Rollen --------------------------------------------------------------------
PRIMARY = NPULS_BLUE  # knoppen, actieve navigatie, links
ACCENT = NPULS_BLUE  # zelfde blauw: oranje heeft als kleine tekst op wit te weinig contrast
HIGHLIGHT = NPULS_ORANGE  # accent in het woordmerk

# Statussen: de kleur zit in icoon of vlak, de tekst blijft altijd INK.
POSITIVE = NPULS_GREEN  # gelukt
WARNING = NPULS_YELLOW  # let op
NEGATIVE = NPULS_ORANGE  # fout
INFO = NPULS_BLUE  # bezig / neutrale info

#: Betrouwbaarheidslabel van het CWF-model. Het rood staat bewust los van
#: ``NEGATIVE``: het hoort bij de betekenis van het label, niet bij de huisstijl.
LABEL_COLORS: dict[str, str] = {
    "Groen": NPULS_GREEN,
    "Oranje": NPULS_ORANGE,
    "Rood": "#B3261E",
}

# --- Neutrale tinten -----------------------------------------------------------
INK = "#2B2B31"  # tekst op wit
MUTED = "#5C5C66"  # gedempte tekst (6,6:1 op wit)
PAGE = "#FAFAFB"  # pagina-achtergrond achter de witte kaarten
SURFACE = "#ECECEE"  # neutraal vlak: niet-actieve knoppen, lege balken
LINE = "#DCDCE0"  # randen en scheidingslijnen
SUBTLE = "#9A9AA2"  # hulplijnen en stippen; te licht voor tekst
HISTORY = "#C4C4CA"  # lijnen van eerdere jaren
HISTORY_LAST = "#77777F"  # lijn van vorig jaar

#: De werkelijke instroom in grafieken: donker, zodat hij niet op een label lijkt.
ACTUAL = INK

#: General Sans is het Npuls-lettertype; Plus Jakarta Sans de meegeleverde vervanger.
FONT_STACK = "'General Sans', 'Plus Jakarta Sans', system-ui, sans-serif"

#: Quasar-kleurmap die op ``ui.colors(...)`` wordt toegepast in de paginaschil.
QUASAR_COLORS = {
    "primary": PRIMARY,
    "secondary": PRIMARY,
    "accent": ACCENT,
    "positive": POSITIVE,
    "negative": NEGATIVE,
    "warning": WARNING,
    "info": INFO,
    "dark": "#000000",
    "dark-page": "#ffffff",
}
