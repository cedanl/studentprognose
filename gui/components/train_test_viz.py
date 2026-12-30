"""Jarenoverzicht op Uitvoeren: van welke jaren leert het model, en wat voorspelt het?

Pure functie die HTML teruggeeft. Elk jaar is een vakje met een vaste betekenis; de
kleur staat nooit alleen, want de tekst in het vakje zegt hetzelfde.
"""

from __future__ import annotations

from gui import theme

CSS = (
    ".sp-years{display:flex;flex-wrap:wrap;gap:6px}"
    ".sp-year{flex:1 1 84px;max-width:150px;border-radius:12px;padding:10px 12px;"
    f"color:{theme.INK};display:flex;flex-direction:column;gap:2px}}"
    ".sp-year b{font-size:17px;font-variant-numeric:tabular-nums}"
    ".sp-year span{font-size:12px;line-height:1.3}"
    f".sp-year.leert{{background:{theme.TINT_BLUE}}}"
    f".sp-year.uitgesloten{{background:{theme.SURFACE}}}"
    ".sp-year.uitgesloten b{text-decoration:line-through}"
    f".sp-year.voorspelt{{background:{theme.PRIMARY};color:#fff}}"
)


def year_roles(
    years: list[int], data_start: int, data_end: int | None, excluded: list[int]
) -> list[tuple[int, str]]:
    """Bepaal per jaar de rol: ``leert``, ``uitgesloten`` of ``voorspelt``.

    Bij meerdere prognosejaren telt elk jaar vóór het laatste prognosejaar mee voor
    een later jaar; het vakje toont dan toch *voorspelt*, want dat is wat je vraagt.

    Args:
        years: Gekozen prognosejaren.
        data_start: Eerste jaar met data.
        data_end: Laatste jaar met bekende instroom, of ``None`` als dat onbekend is.
        excluded: Jaren die de configuratie van het leren uitsluit.

    Returns:
        ``(jaar, rol)`` op volgorde van jaar; leeg zonder prognosejaar.
    """
    if not years:
        return []
    last = max(years) - 1
    if data_end is not None:
        last = min(last, data_end)
    roles = {
        y: "uitgesloten" if y in excluded else "leert"
        for y in range(data_start, last + 1)
    }
    roles.update({y: "voorspelt" for y in years})
    return sorted(roles.items())


def render(
    years: list[int], data_start: int, data_end: int | None, excluded: list[int]
) -> str:
    """HTML met één vakje per jaar; de pagina zet :data:`CSS` erbij. Zie :func:`year_roles` voor de argumenten."""
    text = {
        "leert": "Model leert hiervan",
        "uitgesloten": "Telt niet mee",
        "voorspelt": "Dit voorspel je",
    }
    roles = year_roles(years, data_start, data_end, excluded)
    if not roles:
        return "<div>Kies een prognosejaar om te zien van welke jaren het model leert.</div>"
    cells = "".join(
        f'<div class="sp-year {role}"><b>{year}</b><span>{text[role]}</span></div>'
        for year, role in roles
    )
    return f'<div class="sp-years">{cells}</div>'
