"""ECharts-opties voor de resultatenpagina (pure functies, geen NiceGUI).

Elke functie geeft een optiesdict voor ``ui.echart``. Het aantal reeksen en de
volgorde van de rijen blijven gelijk als alleen de week verandert: dan laat ECharts
de balken en punten naar hun nieuwe plek bewegen in plaats van opnieuw te tekenen.

Kleuren: blauw = prognose, zwart = werkelijke instroom, groen/oranje/rood tint =
betrouwbaarheidslabel. Prognose en werkelijk verschillen ook in vorm.
"""

from __future__ import annotations

from math import ceil, floor

from gui import theme
from gui.applicant_curve import ApplicantCurve

#: Duur (ms) van de overgang naar een andere week.
TRANSITION_MS = 900

#: JavaScript-hulpjes voor tooltips. Opleidingsnamen komen uit het invoerbestand
#: van de gebruiker, dus die gaan altijd door ``esc``.
_JS = (
    "const esc = s => String(s).replace(/[&<>\"']/g, c => '&#' + c.charCodeAt(0) + ';');"
    "const nl = v => v == null ? '—' : Math.round(v).toLocaleString('nl-NL');"
)


def _text(size: int = 12, color: str = theme.MUTED) -> dict:
    return {"fontFamily": theme.FONT_STACK, "fontSize": size, "color": color}


def _base() -> dict:
    return {
        "textStyle": {"fontFamily": theme.FONT_STACK},
        "animationDuration": 700,
        "animationDurationUpdate": TRANSITION_MS,
        "animationEasingUpdate": "cubicInOut",
        "aria": {"enabled": True},
    }


def _tooltip(trigger: str, body: str) -> dict:
    return {
        "trigger": trigger,
        "confine": True,
        "borderColor": theme.LINE,
        "padding": [10, 14],
        "textStyle": _text(13, theme.INK),
        ":formatter": f"params => {{ {_JS} {body} }}",
    }


def _value_axis(**extra) -> dict:
    return {
        "type": "value",
        "axisLabel": {**_text(), ":formatter": "v => v.toLocaleString('nl-NL')"},
        "axisLine": {"show": False},
        "axisTick": {"show": False},
        "splitLine": {"lineStyle": {"color": theme.LINE}},
        **extra,
    }


def _category_axis(data: list, **extra) -> dict:
    return {
        "type": "category",
        "data": data,
        "axisLabel": _text(),
        "axisLine": {"lineStyle": {"color": theme.LINE}},
        "axisTick": {"show": False},
        **extra,
    }


def _shorten(name: str, limit: int = 34) -> str:
    return name if len(name) <= limit else name[: limit - 1].rstrip() + "…"


def programmes(rows: list[dict], x_max: float | None = None) -> dict:
    """Per opleiding de marge, de prognose en (als die bekend is) de werkelijke instroom.

    Args:
        rows: Rijen uit :func:`gui.results_io.programme_rows`, in weergavevolgorde.
        x_max: Vaste bovenkant van de as, zodat die niet verspringt per week.
    """

    def point(row: dict, i: int, key: str) -> dict:
        return {"value": [row.get(key), i], "row": info(row)}

    def info(row: dict) -> dict:
        keys = (
            "naam", "herkomst", "examentype", "voorspelling", "werkelijk",
            "ondergrens", "bovengrens", "betrouwbaarheid",
        )
        return {key: row.get(key) for key in keys}

    margins = []
    for row in rows:
        low, high = row.get("ondergrens"), row.get("bovengrens")
        known = low is not None and high is not None
        margins.append(
            {
                "value": high - low if known else 0,
                "row": info(row),
                "itemStyle": {
                    "color": theme.LABEL_COLORS.get(
                        row.get("betrouwbaarheid"), theme.SUBTLE
                    )
                },
            }
        )
    bar = {"type": "bar", "stack": "marge", "barWidth": 14}
    return {
        **_base(),
        "grid": {"left": 8, "right": 24, "top": 8, "bottom": 28, "containLabel": True},
        "tooltip": {
            **_tooltip(
                "item",
                "const r = params.data.row; if (!r) return '';"
                "let h = `<b>${esc(r.naam)}</b><br>${esc(r.herkomst)} · ${esc(r.examentype)}<br>`;"
                "h += `Prognose <b>${nl(r.voorspelling)}</b>`;"
                "if (r.ondergrens != null) h += ` (${nl(r.ondergrens)}–${nl(r.bovengrens)})`;"
                "if (r.werkelijk != null) h += `<br>Werkelijk <b>${nl(r.werkelijk)}</b>`;"
                "if (r.betrouwbaarheid) h += `<br>Label: ${esc(r.betrouwbaarheid)}`;"
                "return h;",
            )
        },
        "xAxis": _value_axis(
            min=0,
            # Een maximum tussen twee stappen krijgt geen label: dat botst met de vorige.
            axisLabel={
                **_text(),
                "showMaxLabel": not x_max or x_max % 100 == 0 or x_max < 100,
                ":formatter": "v => v.toLocaleString('nl-NL')",
            },
            **({"max": x_max} if x_max else {}),
        ),
        "yAxis": _category_axis(
            [_shorten(r["naam"]) for r in rows],
            inverse=True,
            axisLabel=_text(12, theme.INK),
            axisLine={"show": False},
        ),
        # Smal scherm: de naam boven de balk, zodat de grafiek de volle breedte krijgt.
        "media": [
            {
                "query": {"maxWidth": 520},
                "option": {
                    "yAxis": {
                        "axisLabel": {
                            "inside": True, "margin": 0, "align": "left",
                            "verticalAlign": "bottom", "padding": [0, 0, 9, 0],
                        },
                        "z": 6,
                    },
                    "xAxis": {"splitNumber": 3},
                },
            }
        ],
        "series": [
            {
                **bar,
                "data": [r.get("ondergrens") or 0 for r in rows],
                "itemStyle": {"color": "transparent"},
                "silent": True,
                "tooltip": {"show": False},
            },
            {
                **bar,
                "name": "Marge",
                "data": margins,
                "itemStyle": {"borderRadius": 7, "opacity": 0.38},
                "emphasis": {"itemStyle": {"opacity": 0.6}},
            },
            {
                "name": "Werkelijk",
                "type": "scatter",
                "symbol": "diamond",
                "symbolSize": 15,
                "z": 4,
                "itemStyle": {
                    "color": theme.ACTUAL, "borderColor": "#fff", "borderWidth": 2, "opacity": 1,
                },
                "data": [
                    point(r, i, "werkelijk")
                    for i, r in enumerate(rows)
                    if r.get("werkelijk") is not None
                ],
            },
            {
                "name": "Prognose",
                "type": "scatter",
                "symbolSize": 13,
                "z": 5,
                "itemStyle": {
                    "color": theme.NPULS_BLUE, "borderColor": "#fff", "borderWidth": 2, "opacity": 1,
                },
                "data": [
                    point(r, i, "voorspelling")
                    for i, r in enumerate(rows)
                    if r.get("voorspelling") is not None
                ],
            },
        ],
    }


def _nice_range(low: float, high: float) -> tuple[int, int]:
    """Asgrenzen in ronde getallen, met vier gelijke stappen ertussen."""
    for step in (n * 10**power for power in range(7) for n in (1, 2, 5)):
        bottom = int(max(0, (low - step * 0.1) // step * step))
        if bottom + 4 * step >= high + step * 0.1:
            return bottom, bottom + 4 * step
    return 0, int(high) + 1


def season(
    weeks: list[int],
    points: list[dict],
    current: int,
    *,
    height_hint: str = "Totale voorspelling",
) -> dict:
    """Verloop van de prognose over de voorspelweken, met de gekozen week gemarkeerd.

    Args:
        weeks: Voorspelweken in academische volgorde.
        points: Per week ``voorspelling`` en ``werkelijk``, en eventueel
            ``ondergrens`` en ``bovengrens`` (dan komt er een band omheen).
        current: Index van de gekozen week.
        height_hint: Naam van de lijn in de tooltip.
    """
    low = [p.get("ondergrens") for p in points]
    high = [p.get("bovengrens") for p in points]
    actual = next((p["werkelijk"] for p in points if p.get("werkelijk") is not None), None)
    band = [
        None if lo is None or hi is None else hi - lo for lo, hi in zip(low, high)
    ]
    line = {"type": "line", "symbol": "none", "silent": True}
    known = [
        v
        for v in [*(p["voorspelling"] for p in points), *low, *high, actual]
        if v is not None
    ]
    bottom, top = _nice_range(min(known), max(known)) if known else (0, 1)
    # Het bijschrift staat onder de lijn, tenzij het daar over de as zou vallen.
    near_axis = actual is not None and (actual - bottom) / (top - bottom) < 0.2
    return {
        **_base(),
        "grid": {"left": 8, "right": 20, "top": 26, "bottom": 8, "containLabel": True},
        "tooltip": _tooltip(
            "axis",
            "const p = params.find(x => x.seriesName === 'Prognose'); if (!p) return '';"
            "const d = p.data;"
            f"let h = `Week ${{p.name}}<br>{height_hint} <b>${{nl(d.value)}}</b>`;"
            "if (d.low != null) h += ` (${nl(d.low)}–${nl(d.high)})`;"
            "if (d.actual != null) h += `<br>Werkelijk <b>${nl(d.actual)}</b>`;"
            "return h;",
        ),
        "xAxis": _category_axis(
            [str(w) for w in weeks],
            boundaryGap=False,
        ),
        "yAxis": _value_axis(
            min=bottom, max=top, interval=(top - bottom) / 4
        ),
        "series": [
            {**line, "stack": "band", "data": low, "lineStyle": {"opacity": 0}},
            {
                **line,
                "stack": "band",
                "data": band,
                "lineStyle": {"opacity": 0},
                "areaStyle": {"color": theme.NPULS_BLUE, "opacity": 0.14},
            },
            {
                **line,
                "name": "Werkelijk",
                "data": [actual] * len(weeks),
                "lineStyle": {"color": theme.ACTUAL, "width": 2, "type": "dashed"},
                "endLabel": {"show": False},
                "markPoint": {
                    "silent": True,
                    "symbol": "rect",
                    "symbolSize": 0.1,
                    "data": [{"coord": [0, actual]}] if actual is not None else [],
                    "label": {
                        "formatter": "werkelijk",
                        "position": "insideTopLeft",
                        "align": "left",
                        "offset": [4, -22 if near_axis else 6],
                        **_text(12, theme.INK),
                    },
                },
            },
            {
                "name": "Prognose",
                "type": "line",
                "symbol": "circle",
                "symbolSize": 7,
                "lineStyle": {"color": theme.NPULS_BLUE, "width": 3},
                "itemStyle": {"color": theme.NPULS_BLUE},
                "data": [
                    {
                        "value": p["voorspelling"],
                        "low": p.get("ondergrens"),
                        "high": p.get("bovengrens"),
                        "actual": p.get("werkelijk"),
                    }
                    for p in points
                ],
            },
            {
                "type": "scatter",
                "silent": True,
                "symbolSize": 20,
                "z": 6,
                "itemStyle": {
                    "color": theme.NPULS_BLUE, "borderColor": "#fff", "borderWidth": 4, "opacity": 1,
                    "shadowBlur": 8, "shadowColor": "rgba(20,24,60,.3)",
                },
                "data": [[current, points[current]["voorspelling"]]] if points else [],
            },
        ],
    }


def applicants(curve: ApplicantCurve, year: int, week: int) -> dict:
    """Aanmeldverloop: het prognosejaar in blauw, eerdere jaren in grijs."""
    greys = [theme.HISTORY_LAST, theme.SUBTLE, theme.HISTORY]
    ticks = {p[0]: p[1] for points in curve.years.values() for p in points}
    positions = sorted({*ticks, curve.week_position})
    ticks.setdefault(curve.week_position, week)
    index = {position: i for i, position in enumerate(positions)}
    series = []
    for y in sorted(curve.years):
        values: list[float | None] = [None] * len(positions)
        for position, _week, value in curve.years[y]:
            values[index[position]] = round(value, 1)
        current = y == year
        color = theme.NPULS_BLUE if current else greys[min(year - y, len(greys)) - 1]
        series.append(
            {
                "name": str(y),
                "type": "line",
                "data": values,
                "connectNulls": True,
                "showSymbol": len(curve.years[y]) == 1,
                "z": 3 if current else 2,
                "lineStyle": {"color": color, "width": 3 if current else 1.5},
                "itemStyle": {"color": color},
            }
        )
    if series:
        series[-1]["markLine"] = {
            "silent": True,
            "symbol": "none",
            "lineStyle": {"color": theme.INK, "type": "dotted", "width": 1.5},
            "label": {"formatter": f"week {week}", **_text(12, theme.INK)},
            "data": [{"xAxis": index[curve.week_position]}],
        }
    return {
        **_base(),
        "grid": {"left": 8, "right": 16, "top": 26, "bottom": 34, "containLabel": True},
        "legend": {"bottom": 0, "icon": "roundRect", "itemHeight": 4, "textStyle": _text()},
        "tooltip": _tooltip(
            "axis",
            "return `Week ${params[0].name}` + params.filter(p => p.value != null)"
            ".map(p => `<br>${p.marker} ${esc(p.seriesName)} <b>${nl(p.value)}</b>`).join('');",
        ),
        "xAxis": _category_axis([str(ticks[p]) for p in positions], boundaryGap=False),
        "yAxis": _value_axis(min=0, splitNumber=4),
        "series": series,
    }


def evidence(weeks: list[int], model: list[float], naive: list[float]) -> dict:
    """Fout van het model per week, naast de fout van *evenveel als vorig jaar*.

    Args:
        weeks: Voorspelweken in academische volgorde.
        model: Fout van het model per week, als fractie.
        naive: Fout als je elke opleiding gelijkhoudt aan vorig jaar, als fractie.
    """
    percent = [[round(v * 100, 1) for v in values] for values in (model, naive)]
    known = [v for values in percent for v in values]
    _bottom, top = _nice_range(0, max(known)) if known else (0, 1)

    def line(name: str, data: list[float], color: str, dashed: bool) -> dict:
        return {
            "name": name,
            "type": "line",
            "data": data,
            "symbol": "circle",
            "symbolSize": 7,
            "showSymbol": not dashed or len(data) == 1,
            "lineStyle": {"color": color, "width": 3, "type": "dashed" if dashed else "solid"},
            "itemStyle": {"color": color},
        }

    return {
        **_base(),
        "grid": {"left": 8, "right": 20, "top": 16, "bottom": 34, "containLabel": True},
        "legend": {"bottom": 0, "icon": "roundRect", "itemHeight": 4, "textStyle": _text()},
        "tooltip": _tooltip(
            "axis",
            "return `Week ${params[0].name}` + params.map(p => `<br>${p.marker} "
            "${p.seriesName} <b>${p.value.toLocaleString('nl-NL')}%</b> ernaast`).join('');",
        ),
        "xAxis": _category_axis([str(w) for w in weeks], boundaryGap=False),
        "yAxis": _value_axis(
            min=0,
            max=top,
            interval=top / 4,
            axisLabel={**_text(), ":formatter": "v => v.toLocaleString('nl-NL') + '%'"},
        ),
        "series": [
            line("Model", percent[0], theme.NPULS_BLUE, False),
            line("Evenveel als vorig jaar", percent[1], theme.HISTORY_LAST, True),
        ],
    }


def sector_trend(years: list[int], group: list[float], own: list[float] | None, name: str) -> dict:
    """Instroom als index (eerste jaar = 100): de groep in grijs, jijzelf in blauw.

    Het laatste jaar is de prognose en krijgt een stippellijn. Er zijn altijd vier
    reeksen, zodat de lijnen meebewegen als je een andere sector kiest.

    Args:
        years: Jaren; het laatste is het prognosejaar.
        group: Index van de groep per jaar.
        own: Eigen index per jaar, of ``None`` als je niet in de groep zit.
        name: Naam van de groep in legenda en tooltip.
    """
    gap = [None] * (len(years) - 2)
    known = [*group, *(own or [])]
    # Strak om de lijnen heen, op ronde tientallen.
    bottom, top = floor((min(known) - 1) / 10) * 10, ceil((max(known) + 1) / 10) * 10
    interval = 10 if top - bottom <= 50 else 20

    def pair(label: str, values: list[float] | None, color: str, z: int) -> list[dict]:
        style = {"type": "line", "symbol": "circle", "symbolSize": 8, "z": z,
                 "itemStyle": {"color": color}}
        values = values or []
        return [
            {
                **style,
                "name": label,
                "data": values[:-1],
                "showSymbol": False,
                "lineStyle": {"color": color, "width": 3},
            },
            {
                **style,
                "name": label,
                # Alleen het prognosejaar krijgt een stip.
                "data": [*gap, *({"value": v, "symbolSize": 0} for v in values[-2:-1]), *values[-1:]],
                "lineStyle": {"color": color, "width": 3, "type": "dotted"},
            },
        ]

    return {
        **_base(),
        "grid": {"left": 8, "right": 16, "top": 12, "bottom": 34, "containLabel": True},
        "legend": {
            "bottom": 0, "icon": "roundRect", "itemHeight": 4, "textStyle": _text(),
            "data": [name] if own is None else ["Jij", name],
        },
        "tooltip": _tooltip(
            "axis",
            "const seen = {}; params.forEach(p => { if (p.value != null) seen[p.seriesName] = p; });"
            "return params[0].name + Object.values(seen).map(p => `<br>${p.marker} "
            "${esc(p.seriesName)} <b>${nl(p.value)}</b>`).join('');",
        ),
        "xAxis": _category_axis([str(y) for y in years], boundaryGap=False),
        "yAxis": _value_axis(min=bottom, max=top, interval=interval),
        "series": [
            *pair(name, group, theme.HISTORY_LAST, 2),
            *pair("Jij", own, theme.NPULS_BLUE, 3),
        ],
    }
