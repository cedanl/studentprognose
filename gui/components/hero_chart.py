"""Interactieve voorbeeldgrafiek op de startpagina.

Laat zien hoe de marge rond een prognose smaller wordt van oktober tot september.
Je beweegt, sleept of gebruikt de pijltjestoetsen om een maand te kiezen. De cijfers
zijn verzonnen en dat staat er ook bij.
"""

from __future__ import annotations

import json

from nicegui import ui

from gui import theme

#: Per maand: naam, prognose en halve breedte van de marge (verzonnen).
MONTHS: list[tuple[str, int, int]] = [
    ("oktober", 440, 160),
    ("november", 433, 142),
    ("december", 426, 125),
    ("januari", 419, 108),
    ("februari", 412, 92),
    ("maart", 404, 77),
    ("april", 397, 63),
    ("mei", 393, 50),
    ("juni", 394, 38),
    ("juli", 397, 27),
    ("augustus", 400, 16),
    ("september", 400, 0),
]

#: De grafiek opent op februari, zoals de titel op de startpagina.
START = 4

_LEFT, _RIGHT, _TOP, _BOTTOM = 24.0, 496.0, 14.0, 204.0
_LOW, _HIGH = 270.0, 605.0


def x_position(index: int) -> float:
    """Horizontale plek van een maand in de tekening."""
    return round(_LEFT + (_RIGHT - _LEFT) * index / (len(MONTHS) - 1), 1)


def _y(value: float) -> float:
    return round(_BOTTOM - (_BOTTOM - _TOP) * (value - _LOW) / (_HIGH - _LOW), 1)


def _curve(points: list[tuple[float, float]]) -> str:
    """Vloeiende lijn die precies door alle punten loopt (Catmull-Rom)."""
    parts = []
    for i in range(len(points) - 1):
        before, start = points[max(i - 1, 0)], points[i]
        end, after = points[i + 1], points[min(i + 2, len(points) - 1)]
        c1 = (start[0] + (end[0] - before[0]) / 6, start[1] + (end[1] - before[1]) / 6)
        c2 = (end[0] - (after[0] - start[0]) / 6, end[1] - (after[1] - start[1]) / 6)
        parts.append(" ".join(f"{x:.1f} {y:.1f}" for x, y in (c1, c2, end)))
    return "C" + " C".join(parts)


def readout(index: int) -> dict[str, str]:
    """Teksten bij een maand: kop, getal en toelichting."""
    name, value, half = MONTHS[index]
    if half == 0:
        return {"month": name, "value": str(value), "note": "studenten, de werkelijke instroom"}
    return {
        "month": name,
        "value": str(value),
        "note": f"studenten verwacht, marge {value - half}–{value + half}",
    }


CSS = f"""
.sp-hc {{ position: relative; background: #fff; border-radius: 22px; padding: 22px 24px 16px; }}
.sp-hc-month {{ font-weight: 700; font-size: 16px; }}
.sp-hc-month::first-letter {{ text-transform: uppercase; }}
.sp-hc-line {{ display: flex; align-items: baseline; flex-wrap: wrap; column-gap: 10px; min-height: 48px; }}
.sp-hc-value {{ font-weight: 700; font-size: 40px; line-height: 1.2; color: {theme.NPULS_BLUE};
  font-variant-numeric: tabular-nums; letter-spacing: -.03em; }}
.sp-hc.is-end .sp-hc-value {{ color: {theme.INK}; }}
.sp-hc-note {{ font-size: 14px; }}
.sp-hc-plot {{ position: relative; margin-top: 6px; }}
.sp-hc svg {{ width: 100%; height: auto; display: block; }}
.sp-hc svg text {{ font-family: {theme.FONT_STACK}; font-size: 13px; fill: {theme.MUTED}; }}
.sp-hc svg text.is-on {{ fill: {theme.INK}; font-weight: 700; }}
.sp-hc input {{ position: absolute; inset: 0; width: 100%; height: 100%; margin: 0; opacity: 0;
  cursor: ew-resize; touch-action: pan-y; }}
.sp-hc input:focus-visible + svg {{ outline: 2px solid {theme.NPULS_BLUE}; outline-offset: 4px; border-radius: 12px; }}
.sp-hc .cone {{ clip-path: inset(0 100% 0 0); animation: sp-reveal 1.4s .2s ease-out forwards; }}
.sp-hc .line {{ stroke-dasharray: 1; stroke-dashoffset: 1; animation: sp-draw 1.4s .2s ease-out forwards; }}
.sp-hc .mark {{ transition: transform .18s ease-out; }}
.sp-hc .bar {{ transition: height .18s ease-out, y .18s ease-out; }}
.sp-hc-hint {{ font-size: 12px; color: {theme.MUTED}; margin-top: 8px; }}
@keyframes sp-reveal {{ to {{ clip-path: inset(0 0 0 0); }} }}
@keyframes sp-draw {{ to {{ stroke-dashoffset: 0; }} }}
@media (prefers-reduced-motion: reduce) {{
  .sp-hc .cone {{ clip-path: none; }}
  .sp-hc .line {{ stroke-dashoffset: 0; }}
}}
@media (max-width: 599px) {{
  .sp-hc {{ padding: 18px 16px 14px; }}
  .sp-hc svg text {{ font-size: 21px; }}
  .sp-hc svg text.minor:not(.is-on) {{ display: none; }}
}}
"""


def _html() -> str:
    xs = [x_position(i) for i in range(len(MONTHS))]
    line = [(x, _y(value)) for x, (_, value, _half) in zip(xs, MONTHS)]
    upper = [(x, _y(value + half)) for x, (_, value, half) in zip(xs, MONTHS)]
    lower = [(x, _y(value - half)) for x, (_, value, half) in zip(xs, MONTHS)][::-1]
    cone = (
        f"M{upper[0][0]} {upper[0][1]} {_curve(upper)} "
        f"L{lower[0][0]} {lower[0][1]} {_curve(lower)} Z"
    )
    labels = "".join(
        f'<text x="{x}" y="230" text-anchor="middle" data-i="{i}" '
        f'class="{"" if i in (0, START, 8, 11) else "minor"} {"is-on" if i == START else ""}">'
        f"{'mrt' if name == 'maart' else name[:3]}</text>"
        for i, (x, (name, _, _)) in enumerate(zip(xs, MONTHS))
    )
    text = readout(START)
    _, value, half = MONTHS[START]
    return f"""
<div class="sp-hc">
  <div class="sp-hc-month">{text["month"]}</div>
  <div class="sp-hc-line"><span class="sp-hc-value">{text["value"]}</span>
    <span class="sp-hc-note">{text["note"]}</span></div>
  <div class="sp-hc-plot">
    <input type="range" min="0" max="{len(MONTHS) - 1}" step="1" value="{START}"
      aria-label="Kies een maand" aria-valuetext="{text["month"]}: {text["value"]} {text["note"]}">
    <svg viewBox="0 0 520 238" aria-hidden="true">
      <line x1="{_LEFT}" y1="{_BOTTOM}" x2="{_RIGHT}" y2="{_BOTTOM}" stroke="{theme.LINE}" stroke-width="2"/>
      <path class="cone" d="{cone}" fill="{theme.NPULS_BLUE}" fill-opacity=".16"/>
      <path class="line" pathLength="1" d="M{line[0][0]} {line[0][1]} {_curve(line)}"
        fill="none" stroke="{theme.NPULS_BLUE}" stroke-width="4" stroke-linecap="round"/>
      <circle cx="{line[-1][0]}" cy="{line[-1][1]}" r="8" fill="{theme.HIGHLIGHT}" stroke="#fff" stroke-width="3"/>
      <g class="mark" style="transform: translateX({xs[START]}px)">
        <rect class="bar" x="-3" width="6" rx="3" y="{_y(value + half)}"
          height="{_y(value - half) - _y(value + half):.1f}" fill="{theme.NPULS_BLUE}" fill-opacity=".45"/>
        <circle class="dot" cx="0" cy="{_y(value)}" r="10" fill="{theme.NPULS_BLUE}" stroke="#fff" stroke-width="4"/>
      </g>
      {labels}
    </svg>
  </div>
  <div class="sp-hc-hint">Beweeg of sleep over de grafiek. Voorbeeld met verzonnen cijfers.</div>
</div>"""


def _script() -> str:
    steps = [
        {
            **readout(i),
            "x": x_position(i),
            "y": _y(value),
            "top": _y(value + half),
            "bottom": _y(value - half),
            "end": half == 0,
        }
        for i, (_, value, half) in enumerate(MONTHS)
    ]
    # Luisteren op document: dat werkt ook als de grafiek later opnieuw verschijnt.
    return f"""<script>(() => {{
  const steps = {json.dumps(steps)}, left = {_LEFT / 520}, right = {_RIGHT / 520};
  const show = (box, i) => {{
    const s = steps[i], q = c => box.querySelector(c), input = q('input');
    input.value = i;
    input.setAttribute('aria-valuetext', `${{s.month}}: ${{s.value}} ${{s.note}}`);
    q('.sp-hc-month').textContent = s.month;
    q('.sp-hc-value').textContent = s.value;
    q('.sp-hc-note').textContent = s.note;
    box.classList.toggle('is-end', s.end);
    q('.mark').style.transform = `translateX(${{s.x}}px)`;
    q('.bar').setAttribute('y', s.top);
    q('.bar').setAttribute('height', s.bottom - s.top);
    q('.dot').setAttribute('cy', s.y);
    q('.dot').setAttribute('fill', s.end ? '{theme.HIGHLIGHT}' : '{theme.NPULS_BLUE}');
    box.querySelectorAll('text').forEach(t => t.classList.toggle('is-on', +t.dataset.i === i));
  }};
  let last = {START}, pointer = false;
  const pick = e => {{
    if (!e.target.matches?.('.sp-hc input')) return;
    const r = e.target.getBoundingClientRect();
    const f = ((e.clientX - r.left) / r.width - left) / (right - left);
    last = Math.max(0, Math.min(steps.length - 1, Math.round(f * (steps.length - 1))));
    show(e.target.closest('.sp-hc'), last);
  }};
  document.addEventListener('pointermove', pick);
  document.addEventListener('pointerdown', pick);
  // De schuif zelf rekent met een iets andere breedte: bij de muis telt de plek van de aanwijzer.
  document.addEventListener('pointerdown', () => pointer = true, true);
  for (const n of ['pointerup', 'pointercancel']) document.addEventListener(n, () => setTimeout(() => pointer = false), true);
  document.addEventListener('input', e => {{
    if (e.target.matches?.('.sp-hc input')) show(e.target.closest('.sp-hc'), pointer ? last : +e.target.value);
  }});
}})();</script>"""


def add_assets() -> None:
    """Zet de opmaak en het script op de pagina (één keer per pagina)."""
    ui.add_css(CSS)
    ui.add_body_html(_script())


def render() -> None:
    """Teken de grafiek; :func:`add_assets` moet al zijn aangeroepen."""
    # Vaste HTML zonder invoer van gebruikers, dus opschonen is niet nodig.
    ui.html(_html(), sanitize=False).classes("w-full")
