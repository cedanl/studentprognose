"""Fictieve cijfers voor het samenwerkingsvoorbeeld (Ruilspiegel, Landelijk beeld).

Alles hier is verzonnen: er is geen koppeling met echte instellingen en er wordt
niets verstuurd. De twee pagina's laten alleen zien hoe "geef om te krijgen" zou
kunnen werken. Beide pagina's lezen dezelfde cijfers, zodat de sectortotalen op
het landelijk beeld precies de som zijn van de opleidingen in de ruilspiegel.

Pure logica zonder NiceGUI, zodat alles los te testen is.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from functools import cache
from statistics import median, quantiles

#: Collegejaar waarvoor het voorbeeld voorspelt.
FORECAST_YEAR = 2027
#: Gerealiseerde jaren in de trendgrafiek.
HISTORY_YEARS = (2022, 2023, 2024, 2025, 2026)
#: Week waarin het voorbeeld speelt.
WEEK = 5
#: Een groepscijfer verschijnt pas vanaf dit aantal andere instellingen.
MIN_GROUP = 5
#: Tot dit verschil (procentpunt) met de groep noemen we een cijfer "in lijn".
IN_LINE_MARGIN = 4

HBO = "hbo"
WO = "wo"

IN_LINE = "in_line"
ABOVE = "above"
BELOW = "below"
HIDDEN = "hidden"


def pct_change(new: float, old: float) -> int:
    """Verandering in hele procenten."""
    return round((new / old - 1) * 100)


@dataclass(frozen=True)
class Programme:
    """Eén opleiding van de fictieve eigen instelling.

    Attributes:
        name: Opleidingsnaam.
        sector: Sector waarin de opleiding op het landelijk beeld meetelt.
        applicants_last: Aanmeldingen in dezelfde week vorig jaar.
        applicants_now: Aanmeldingen tot en met deze week.
        intake_last: Instroom vorig jaar.
        forecast: Voorspelde instroom.
        peers_forecast: Verwachte groei (%) per vergelijkbare instelling.
        peers_applicants: Groei van de aanmeldingen (%) per instelling.
    """

    name: str
    sector: str
    applicants_last: int
    applicants_now: int
    intake_last: int
    forecast: int
    peers_forecast: tuple[int, ...]
    peers_applicants: tuple[int, ...]

    @property
    def growth(self) -> int:
        """Verwachte groei van de instroom in procenten."""
        return pct_change(self.forecast, self.intake_last)

    @property
    def applicant_growth(self) -> int:
        """Groei van de aanmeldingen in procenten."""
        return pct_change(self.applicants_now, self.applicants_last)

    @property
    def n_peers(self) -> int:
        return len(self.peers_forecast)


@dataclass(frozen=True)
class Band:
    """Groepscijfer: het midden en de middelste helft van de groep."""

    low: int
    mid: int
    high: int


def group_band(values: tuple[int, ...]) -> Band | None:
    """Vat de groep samen, of ``None`` als de groep te klein is om te tonen."""
    if len(values) < MIN_GROUP:
        return None
    q1, _, q3 = quantiles(values, n=4, method="inclusive")
    return Band(round(q1), round(median(values)), round(q3))


def mirror_position(programme: Programme) -> str:
    """Waar staat de eigen prognose ten opzichte van de groep?

    Pas een afwijking als de prognose buiten de middelste helft valt én meer dan
    :data:`IN_LINE_MARGIN` van het midden ligt. Anders zou een verschil van een
    paar studenten bij een eensgezinde groep al als afwijking gelden.
    """
    band = group_band(programme.peers_forecast)
    if band is None:
        return HIDDEN
    if abs(programme.growth - band.mid) <= IN_LINE_MARGIN:
        return IN_LINE
    if programme.growth < band.low:
        return BELOW
    if programme.growth > band.high:
        return ABOVE
    return IN_LINE


def fmt_pct(value: int) -> str:
    """Percentage met teken: ``+3%``, ``−12%`` of ``0%``."""
    if value == 0:
        return "0%"
    return f"{'+' if value > 0 else '−'}{abs(value)}%"


def fmt_int(value: int) -> str:
    """Geheel getal met Nederlandse duizendtalpunt."""
    return f"{value:,}".replace(",", ".")


def differs_before_applying(programme: Programme) -> bool:
    """Zit het verschil met de groep al in de aanmeldingen?"""
    position = mirror_position(programme)
    band = group_band(programme.peers_applicants)
    if band is None or position not in (ABOVE, BELOW):
        return False
    if position == BELOW:
        return programme.applicant_growth < band.low
    return programme.applicant_growth > band.high


def mirror_reading(programme: Programme) -> str:
    """Leg in gewone taal uit waar het verschil met de groep zit."""
    position = mirror_position(programme)
    if position == HIDDEN:
        return (
            f"Maar {programme.n_peers} andere instellingen deelden deze opleiding. "
            f"Vanaf {MIN_GROUP} verschijnt de vergelijking, zodat niemand te "
            "herleiden is."
        )
    if position == IN_LINE:
        return (
            "Je verwachting past bij die van de groep. Wat hier speelt, speelt "
            "waarschijnlijk ook bij anderen."
        )
    direction = "lager" if position == BELOW else "hoger"
    if differs_before_applying(programme):
        return (
            f"Je verwachting ligt {direction} dan bij de groep, en dat zie je al "
            "in de aanmeldingen. Het verschil lijkt dus vóór het aanmelden te "
            "ontstaan: denk aan werving, aanbod of regio."
        )
    return (
        f"Je aanmeldingen lopen gelijk op met de groep, maar je verwachting ligt "
        f"{direction}. Het verschil lijkt dus ná het aanmelden te ontstaan: denk "
        "aan selectie, matching of afhakers voor de start."
    )


def mirror_question(programme: Programme) -> str:
    """Een open vraag om het gesprek aan tafel te starten."""
    position = mirror_position(programme)
    if position == HIDDEN:
        return "Wie aan tafel heeft een opleiding die hierop lijkt, en wil meedoen?"
    if position == IN_LINE:
        return "Wat doen jullie met deze verwachting, en doet je buur hetzelfde?"
    if position == ABOVE:
        return "Wat doen jullie hier anders, en zou dat elders ook werken?"
    if differs_before_applying(programme):
        return "Wie zag de aanmeldingen ook teruglopen, en wat hielp om dat te keren?"
    return "Wie verliest ook studenten tussen aanmelding en start, en wat hielp?"


def _spread(seed: int, centre: int, width: int, n: int) -> tuple[int, ...]:
    """Vaste, verzonnen reeks rond ``centre`` (steeds dezelfde uitkomst)."""
    rng = random.Random(seed)
    return tuple(round(rng.gauss(centre, width)) for _ in range(n))


# (naam, sector, aanm. vorig, aanm. nu, instroom vorig, prognose,
#  groei groep, groei aanmeldingen groep, aantal andere instellingen)
_PROGRAMMES = (
    ("Verpleegkunde", "Gezondheid", 412, 358, 286, 246, -3, -2, 9),
    ("Fysiotherapie", "Gezondheid", 298, 304, 148, 150, 1, 2, 7),
    ("HBO-ICT", "Techniek", 365, 322, 254, 226, -10, -11, 9),
    ("Werktuigbouwkunde", "Techniek", 142, 146, 104, 107, 2, 2, 8),
    ("Commerciële Economie", "Economie", 338, 341, 241, 208, -2, 1, 9),
    ("Accountancy", "Economie", 96, 92, 71, 68, -6, -5, 6),
    ("Leraar Basisonderwijs", "Onderwijs", 171, 201, 139, 163, 5, 6, 9),
    ("Social Work", "Gedrag en maatschappij", 264, 257, 198, 193, -3, -4, 8),
    ("Watermanagement", "Techniek", 48, 53, 33, 36, 0, 0, 3),
)


@cache
def programmes() -> tuple[Programme, ...]:
    """Opleidingen van de fictieve eigen instelling, met de groep erbij."""
    return tuple(
        Programme(
            name,
            sector,
            a_last,
            a_now,
            i_last,
            forecast,
            _spread(100 + i, growth, 4, n),
            _spread(200 + i, a_growth, 4, n),
        )
        for i, (name, sector, a_last, a_now, i_last, forecast, growth, a_growth, n) in enumerate(
            _PROGRAMMES
        )
    )


def programme_by_name(name: str | None) -> Programme | None:
    """Zoek een opleiding op naam; ``None`` als die niet bestaat."""
    return next((p for p in programmes() if p.name == name), None)


def ordered_programmes() -> list[Programme]:
    """Grootste verschil met de groep eerst; verborgen opleidingen onderaan."""

    def key(p: Programme) -> tuple[bool, int]:
        band = group_band(p.peers_forecast)
        return (band is None, -abs(p.growth - band.mid) if band else 0)

    return sorted(programmes(), key=key)


# --- Landelijk beeld ----------------------------------------------------------


@dataclass(frozen=True)
class SectorView:
    """Eén sector: instroom per jaar van alle deelnemers en van jezelf.

    De laatste waarde in elke reeks is de prognose voor :data:`FORECAST_YEAR`.
    """

    name: str
    total: tuple[int, ...]
    own: tuple[int, ...] | None

    @property
    def growth(self) -> int:
        return pct_change(self.total[-1], self.total[-2])

    @property
    def own_growth(self) -> int | None:
        return None if self.own is None else pct_change(self.own[-1], self.own[-2])


#: Deelnemers aan het voorbeeld, exclusief de eigen instelling.
PARTICIPANTS = {HBO: 9, WO: 5}

# Totalen van de ándere deelnemers per type: vijf jaren instroom plus prognose.
_OTHERS: dict[str, dict[str, tuple[int, ...]]] = {
    HBO: {
        "Techniek": (5120, 5210, 5080, 4890, 4710, 4380),
        "Gezondheid": (4350, 4240, 4180, 4060, 3990, 3905),
        "Economie": (6480, 6390, 6150, 5920, 5760, 5590),
        "Onderwijs": (2380, 2290, 2310, 2420, 2530, 2660),
        "Gedrag en maatschappij": (3560, 3510, 3440, 3380, 3290, 3185),
    },
    WO: {
        "Techniek": (3140, 3290, 3410, 3480, 3510, 3440),
        "Gezondheid": (1980, 2010, 2040, 2030, 2050, 2070),
        "Economie": (3620, 3710, 3690, 3580, 3490, 3350),
        "Onderwijs": (410, 400, 420, 430, 450, 470),
        "Gedrag en maatschappij": (4180, 4290, 4210, 4090, 3960, 3840),
    },
}

# Eigen instroom 2022-2025 per sector; 2026 en de prognose volgen uit programmes().
_OWN_HISTORY: dict[str, tuple[int, ...]] = {
    "Techniek": (418, 421, 409, 401),
    "Gezondheid": (452, 449, 446, 438),
    "Economie": (349, 342, 330, 321),
    "Onderwijs": (121, 118, 124, 131),
    "Gedrag en maatschappij": (214, 211, 207, 202),
}

SECTORS = tuple(_OWN_HISTORY)


def own_sector_series(sector: str) -> tuple[int, ...]:
    """Eigen instroom per jaar plus prognose, opgeteld uit de opleidingen."""
    mine = [p for p in programmes() if p.sector == sector]
    return (
        *_OWN_HISTORY[sector],
        sum(p.intake_last for p in mine),
        sum(p.forecast for p in mine),
    )


def sector_views(scope: str = "all") -> list[SectorView]:
    """Landelijk beeld per sector.

    Args:
        scope: ``"all"``, :data:`HBO` of :data:`WO`. De eigen instelling is een
            hogeschool en telt dus niet mee bij :data:`WO`.
    """
    kinds = (HBO, WO) if scope == "all" else (scope,)
    views = []
    for sector in SECTORS:
        own = own_sector_series(sector) if HBO in kinds else None
        series = [_OTHERS[kind][sector] for kind in kinds]
        if own is not None:
            series.append(own)
        views.append(
            SectorView(sector, tuple(sum(year) for year in zip(*series, strict=True)), own)
        )
    return views


def overall(scope: str = "all") -> SectorView:
    """Alle sectoren samen."""
    views = sector_views(scope)
    total = tuple(sum(year) for year in zip(*(v.total for v in views), strict=True))
    own = None
    if all(v.own is not None for v in views):
        own = tuple(sum(year) for year in zip(*(v.own for v in views if v.own), strict=True))
    return SectorView("Alle sectoren", total, own)


def participant_count(scope: str = "all") -> int:
    """Aantal deelnemers in het beeld, inclusief de eigen instelling."""
    if scope == WO:
        return PARTICIPANTS[WO]
    others = PARTICIPANTS[HBO] + (PARTICIPANTS[WO] if scope == "all" else 0)
    return others + 1


def national_position(view: SectorView) -> str:
    """Volgt de eigen instelling het landelijke beeld in deze sector?"""
    if view.own_growth is None:
        return HIDDEN
    difference = view.own_growth - view.growth
    if abs(difference) <= IN_LINE_MARGIN:
        return IN_LINE
    return ABOVE if difference > 0 else BELOW


def _movement(growth: int) -> str:
    if growth == 0:
        return "blijft gelijk"
    return f"{'groeit' if growth > 0 else 'daalt'} met {abs(growth)}%"


def board_sentence(view: SectorView, scope: str = "all") -> str:
    """Eén zin die je zo aan je bestuur kunt voorleggen."""
    group = {
        "all": "alle deelnemende instellingen",
        HBO: "de deelnemende hogescholen",
        WO: "de deelnemende universiteiten",
    }[scope]
    subject = "alle sectoren samen" if view.name == "Alle sectoren" else view.name
    if view.own_growth is None:
        return (
            f"De verwachte instroom in {subject} {_movement(view.growth)} bij {group}."
        )
    conclusion = {
        IN_LINE: "Wij volgen daarmee het gezamenlijke beeld.",
        ABOVE: "Wij liggen daarmee boven het gezamenlijke beeld.",
        BELOW: "Wij blijven daarmee achter op het gezamenlijke beeld.",
    }[national_position(view)]
    return (
        f"Onze verwachte instroom in {subject} {_movement(view.own_growth)}. Bij "
        f"{group} samen is dat {fmt_pct(view.growth)}. {conclusion}"
    )


def national_headline(total: SectorView) -> str:
    """De conclusie boven het landelijk beeld, in één zin."""
    if total.own_growth is None:
        if total.growth == 0:
            return "De universiteiten verwachten evenveel studenten"
        return f"De universiteiten verwachten {'meer' if total.growth > 0 else 'minder'} studenten"
    return {
        IN_LINE: "Jouw instroom volgt het gezamenlijke beeld",
        ABOVE: "Jouw instroom ligt boven het gezamenlijke beeld",
        BELOW: "Jouw instroom blijft achter op het gezamenlijke beeld",
    }[national_position(total)]


def national_question(view: SectorView) -> str:
    """Een open vraag om het gesprek aan tafel te starten."""
    position = national_position(view)
    if position == BELOW:
        return "Wat weten anderen over deze sector dat wij nog niet weten?"
    if position == ABOVE:
        return "Trekken wij studenten van elkaar, of groeit de groep als geheel?"
    if view.growth < 0:
        return "Iedereen ziet deze daling. Wat kunnen we hier samen aan doen?"
    return "Wat kunnen we in deze sector beter samen oppakken dan ieder apart?"


def index_series(series: tuple[int, ...]) -> list[float]:
    """Reeks als index met het eerste jaar op 100."""
    return [round(value / series[0] * 100, 1) for value in series]
