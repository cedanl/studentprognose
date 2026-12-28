"""Elk icoon in de GUI moet een vertaling naar Font Awesome hebben.

Zonder vertaling toont Quasar de naam van het icoon als gewone tekst.
"""

import re
from pathlib import Path

from gui.components.icons import ICONS

GUI = Path(__file__).resolve().parents[2] / "gui"


def test_every_icon_has_a_translation():
    pattern = re.compile(r"""(?:\bicon=|ui\.icon\(\s*|icon-right=|expand-icon=)["']([a-z_0-9]+)["']""")
    used = {
        name: path.name
        for path in GUI.rglob("*.py")
        for name in pattern.findall(path.read_text("utf-8"))
    }
    assert len(used) > 20, "het patroon herkent de iconen niet meer"
    assert {n: f for n, f in used.items() if n not in ICONS} == {}


def test_colors_come_from_the_theme():
    """Losse kleurcodes horen in theme.py, zodat het palet op één plek staat."""
    allowed = {"#fff", "#ffffff", "#000", "#000000"}
    found = {}
    for path in GUI.rglob("*.py"):
        if path.name == "theme.py":
            continue
        codes = {c.lower() for c in re.findall(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b", path.read_text("utf-8"))}
        # '#350' is een issuenummer, geen kleur.
        codes = {c for c in codes if not (len(c) == 4 and c[1:].isdigit())} | (codes & allowed)
        if extra := codes - allowed:
            found[path.name] = extra
    assert found == {}
