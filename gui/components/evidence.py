"""Bewijs in beeld: zat het model dichterbij dan *evenveel als vorig jaar*?

Dezelfde weergave op Resultaten (per week) en op Benchmark (per jaar). De tekst zegt
gewoon wie er dichterbij zat, ook als dat vorig jaar was.
"""

from __future__ import annotations

from nicegui import ui

from gui import results_io, theme

CSS = f"""
.sp-vs {{ display: grid; width: 100%; grid-template-columns: max-content minmax(0, 1fr) max-content;
  align-items: center; gap: 10px 14px; font-size: 14px; }}
.sp-vs-track {{ height: 18px; border-radius: 6px; background: {theme.PAGE}; }}
.sp-vs-bar {{ height: 100%; border-radius: 0 6px 6px 0; transition: width .9s ease-in-out; }}
.sp-vs b {{ font-variant-numeric: tabular-nums; }}
"""

#: Verschil (in procentpunt) waaronder de twee gelijk heten.
_EQUAL = 0.005


def verdict(model: float, naive: float) -> str:
    """Eén zin over wie er dichterbij zat.

    Args:
        model: Fout van het model, als fractie.
        naive: Fout van *evenveel als vorig jaar*, als fractie.
    """
    if abs(model - naive) < _EQUAL:
        return "Het model zat er even ver naast als wanneer je vorig jaar aanhoudt."
    if model < naive:
        return "Het model zat dichterbij dan wanneer je vorig jaar aanhoudt."
    return "Vorig jaar aanhouden was hier beter dan het model."


def bars_html(model: float, naive: float) -> str:
    """Twee balken met de fout van het model en die van vorig jaar."""
    top = max(model, naive) or 1
    rows = (
        ("Model", model, theme.PRIMARY),
        ("Evenveel als vorig jaar", naive, theme.SUBTLE),
    )
    return '<div class="sp-vs">' + "".join(
        f'<span>{name}</span><div class="sp-vs-track"><div class="sp-vs-bar" '
        f'style="width:{value / top * 100:.1f}%;background:{color}"></div></div>'
        f"<b>{results_io.format_percentage(value, 1)} ernaast</b>"
        for name, value, color in rows
    ) + "</div>"


def explanation() -> None:
    """Uitklapbare uitleg over hoe de fout is berekend."""
    with ui.expansion("Hoe is dit berekend?", icon="help").props("dense").classes(
        "w-full"
    ):
        ui.label(
            "Per opleiding, herkomst en examentype kijken we hoeveel studenten de "
            "voorspelling ernaast zat. Die afwijkingen tellen we op en delen we door de "
            "werkelijke instroom. Alleen opleidingen waarvan we ook de instroom van "
            "vorig jaar kennen tellen mee, zodat de vergelijking eerlijk is. Het model "
            "kende bij het voorspellen alleen eerdere jaren."
        ).classes("text-sm").style("max-width:75ch")
