"""Korte rondleiding: licht één onderdeel per keer uit, met uitleg ernaast.

Werkt volledig in de browser. De onderdelen worden gevonden met een CSS-klasse; staat er
een niet op de pagina, dan slaat de rondleiding hem over.
"""

from __future__ import annotations

import json

from nicegui import ui

from gui import theme

CSS = f"""
.sp-tour-hole {{ position: fixed; z-index: 7000; border-radius: 20px; pointer-events: none;
  box-shadow: 0 0 0 9999px rgba(20,24,60,.58); transition: all .3s ease; }}
.sp-tour-block {{ position: fixed; inset: 0; z-index: 6999; }}
.sp-tour {{ position: fixed; z-index: 7001; width: min(360px, calc(100vw - 32px)); background: #fff;
  color: {theme.INK}; border-radius: 18px; padding: 18px 20px; box-shadow: 0 16px 48px rgba(20,24,60,.3); }}
.sp-tour h2 {{ font-size: 18px; font-weight: 700; margin: 2px 0 6px; line-height: 1.3; }}
.sp-tour p {{ font-size: 14px; line-height: 1.55; margin: 0; }}
.sp-tour small {{ font-size: 12px; color: {theme.MUTED}; }}
.sp-tour-row {{ display: flex; justify-content: space-between; align-items: center; margin-top: 14px; }}
.sp-tour button {{ font: inherit; font-size: 14px; font-weight: 600; border: 0; cursor: pointer;
  border-radius: 999px; padding: 8px 16px; background: transparent; color: {theme.INK}; }}
.sp-tour button.go {{ background: {theme.PRIMARY}; color: #fff; }}
"""

_SCRIPT = """<script>
window.spTour = steps => {
  document.querySelectorAll('.sp-tour,.sp-tour-hole,.sp-tour-block').forEach(e => e.remove());
  steps = steps.filter(s => document.querySelector(s.target)?.offsetParent);
  if (!steps.length) return;
  const make = c => document.body.appendChild(Object.assign(document.createElement('div'), {className: c}));
  const block = make('sp-tour-block'), hole = make('sp-tour-hole'), box = make('sp-tour');
  const back = document.activeElement;
  box.setAttribute('role', 'dialog'); box.setAttribute('aria-modal', 'true'); box.setAttribute('aria-label', 'Rondleiding');
  let i = 0;
  const place = () => {
    const r = document.querySelector(steps[i].target)?.getBoundingClientRect();
    if (!r) return end();
    const h = Math.min(r.height, innerHeight * .55);
    Object.assign(hole.style, {left: r.left - 8 + 'px', top: r.top - 8 + 'px', width: r.width + 16 + 'px', height: h + 16 + 'px'});
    const below = r.top + h + 24, fits = below + box.offsetHeight < innerHeight - 12;
    box.style.top = (fits ? below : Math.max(12, r.top - box.offsetHeight - 24 > 70 ? r.top - box.offsetHeight - 24 : innerHeight - box.offsetHeight - 16)) + 'px';
    box.style.left = Math.max(16, Math.min(r.left, innerWidth - box.offsetWidth - 16)) + 'px';
  };
  const show = n => {
    i = n;
    const s = steps[i], last = i === steps.length - 1;
    box.innerHTML = '<small></small><h2></h2><p></p><div class="sp-tour-row"><button class="stop"></button><span><button class="prev">Vorige</button><button class="go"></button></span></div>';
    const q = c => box.querySelector(c);
    q('small').textContent = `Stap ${i + 1} van ${steps.length}`;
    q('h2').textContent = s.title; q('p').textContent = s.text;
    q('.stop').textContent = 'Overslaan'; q('.stop').style.visibility = last ? 'hidden' : '';
    q('.prev').style.display = i ? '' : 'none'; q('.go').textContent = last ? 'Klaar' : 'Volgende';
    q('.stop').onclick = end; q('.prev').onclick = () => show(i - 1); q('.go').onclick = () => last ? end() : show(i + 1);
    const el = document.querySelector(s.target);
    scrollTo({top: Math.max(0, el.getBoundingClientRect().top + scrollY - 130), behavior: 'instant'});
    place(); q('.go').focus({preventScroll: true});
  };
  const key = e => {
    if (e.key === 'Escape') { e.stopPropagation(); end(); }
    if (e.key === 'Tab') {
      const b = [...box.querySelectorAll('button')].filter(x => x.offsetParent && x.style.visibility !== 'hidden');
      const edge = e.shiftKey ? b[0] : b[b.length - 1];
      if (document.activeElement === edge) { e.preventDefault(); (e.shiftKey ? b[b.length - 1] : b[0]).focus(); }
    }
  };
  function end() {
    removeEventListener('resize', place); removeEventListener('scroll', place, true); document.removeEventListener('keydown', key, true);
    [block, hole, box].forEach(e => e.remove()); back?.focus?.({preventScroll: true});
  }
  addEventListener('resize', place); addEventListener('scroll', place, true); document.addEventListener('keydown', key, true);
  show(0);
};
</script>"""


def add_assets() -> None:
    """Zet opmaak en script op de pagina (één keer per pagina)."""
    ui.add_css(CSS)
    ui.add_body_html(_SCRIPT)


def start(steps: list[tuple[str, str, str]], *, delay_ms: int = 0) -> None:
    """Start de rondleiding in de browser van deze gebruiker.

    Args:
        steps: ``(CSS-selector, titel, tekst)`` per stap.
        delay_ms: Wachttijd, zodat de grafieken eerst kunnen verschijnen.
    """
    data = [{"target": target, "title": title, "text": text} for target, title, text in steps]
    ui.run_javascript(f"setTimeout(() => spTour({json.dumps(data)}), {delay_ms})")
