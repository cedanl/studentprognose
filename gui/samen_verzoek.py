"""Eén-op-één vergelijken: een verzoek aan een andere instelling (verzonnen voorbeeld).

Pure logica zonder NiceGUI. De regels van het delen staan hier op één plek:

* niemand ziet cijfers van de ander voordat die akkoord geeft;
* wat de een niet deelt, ziet de ander ook niet van zichzelf terug: altijd wederzijds;
* *nu niet* en stoppen kunnen altijd, zonder uitleg.

De cijfers van de andere instelling zijn dezelfde als in het groepscijfer van de
Ruilspiegel (zie :mod:`gui.samen_data`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from gui import samen_data as data
from gui.samen_data import Programme, fmt_int, pct_change

ME = "Hogeschool A"

# Wat je kunt delen.
APPLICANTS = "applicants"
INTAKE = "intake"
STORY = "story"
ITEMS: dict[str, str] = {
    APPLICANTS: "Aanmeldingen",
    INTAKE: "Instroom en prognose",
    STORY: "Wat we zelf doen",
}

# Stand van het verzoek.
DRAFT = "draft"
SENT = "sent"
SHARED = "shared"
PLANNED = "planned"
DECLINED = "declined"
STOPPED = "stopped"

#: Zo lang blijft de vergelijking open, in dagen.
PERIODS = (14, 30, 90)
MAX_QUESTION = 200
SLOTS = ("dinsdag 10.00 uur", "woensdag 14.00 uur", "vrijdag 11.00 uur")

OWN_STORY = "Wij mailen aanmelders één keer, in juni."


@dataclass(frozen=True)
class Partner:
    """Een andere hogeschool die vindbaar wil zijn.

    Attributes:
        name: Verzonnen naam.
        profile: Grootte en regio; geen cijfers, want die zie je pas na akkoord.
        size: Grootte van de opleiding ten opzichte van die van jou.
        story: Wat deze hogeschool zelf doet, in één zin.
    """

    name: str
    profile: str
    size: float
    story: str


#: Volgorde = plek in ``peers_forecast`` en ``peers_applicants`` van een opleiding.
_PARTNERS = (
    Partner(
        "Hogeschool B", "Even groot, andere regio", 1.1,
        "Wij bellen elke aanmelder in mei en nodigen ze uit voor een dag meelopen.",
    ),
    Partner(
        "Hogeschool C", "Groter, zelfde regio", 1.9,
        "Wij hebben de matching dit jaar verplaatst van juni naar april.",
    ),
    Partner(
        "Hogeschool D", "Even groot, zelfde regio", 0.95,
        "Wij werken sinds dit jaar samen met vier mbo-scholen in de buurt.",
    ),
    Partner(
        "Hogeschool E", "Groter, andere regio", 1.6,
        "Wij doen minder open dagen, maar wel met studenten erbij.",
    ),
)


def partners(programme: Programme) -> list[Partner]:
    """Instellingen die deze opleiding delen én gevonden willen worden."""
    return list(_PARTNERS[: min(len(_PARTNERS), programme.n_peers - 1)])


def hidden_partners(programme: Programme) -> int:
    """Aantal instellingen dat wel meedoet, maar niet vindbaar wil zijn."""
    return programme.n_peers - len(partners(programme))


@dataclass(frozen=True)
class Figures:
    """De cijfers van één instelling voor één opleiding."""

    applicants_last: int
    applicants_now: int
    intake_last: int
    forecast: int
    story: str

    @property
    def applicant_growth(self) -> int:
        return pct_change(self.applicants_now, self.applicants_last)

    @property
    def growth(self) -> int:
        return pct_change(self.forecast, self.intake_last)

    def lines(self, item: str) -> list[tuple[str, str]]:
        """Regels (omschrijving, waarde) voor één onderdeel."""
        if item == APPLICANTS:
            return [
                ("Aangemeld vorig jaar", fmt_int(self.applicants_last)),
                ("Aangemeld nu", fmt_int(self.applicants_now)),
            ]
        if item == INTAKE:
            return [
                (f"Instroom {data.FORECAST_YEAR - 1}", fmt_int(self.intake_last)),
                (f"Prognose {data.FORECAST_YEAR}", fmt_int(self.forecast)),
            ]
        return [("Toelichting", self.story)]


def own_figures(programme: Programme) -> Figures:
    """De cijfers van Hogeschool A."""
    return Figures(
        programme.applicants_last,
        programme.applicants_now,
        programme.intake_last,
        programme.forecast,
        OWN_STORY,
    )


def partner_figures(programme: Programme, partner: Partner) -> Figures:
    """De cijfers van de ander, met dezelfde groei als in het groepscijfer."""
    index = _PARTNERS.index(partner)

    def grown(base: int, growth: int) -> tuple[int, int]:
        last = max(60, round(base * partner.size))
        return last, round(last * (1 + growth / 100))

    return Figures(
        *grown(programme.applicants_last, programme.peers_applicants[index]),
        *grown(programme.intake_last, programme.peers_forecast[index]),
        partner.story,
    )


def suggested_question(programme: Programme) -> str:
    """Voorzet voor de vraag in het verzoek, passend bij de eigen situatie."""
    position = data.mirror_position(programme)
    if position == data.HIDDEN:
        return "Wij zijn met weinig hogescholen met deze opleiding. Zullen we samen kijken?"
    if position == data.ABOVE:
        return "Wij groeien harder dan de groep. Zien jullie dat ook, en waar komt het door?"
    if position == data.BELOW and data.differs_before_applying(programme):
        return "Wij krijgen minder aanmeldingen dan de groep. Zien jullie dat ook?"
    if position == data.BELOW:
        return "Wij verliezen studenten ná het aanmelden. Hoe houden jullie ze vast?"
    return "Wij verwachten hetzelfde als de groep. Wat doen jullie met deze verwachting?"


@dataclass
class Request:
    """Eén verzoek, van eerste keuze tot afscheid.

    Elke stap werkt alleen vanuit de juiste stand en geeft anders ``False`` terug. Een
    dubbele klik of een oud tabblad verandert dus niets.
    """

    programme: str
    question: str = ""
    partner: Partner | None = None
    items: set[str] = field(default_factory=lambda: set(ITEMS))
    days: int = 30
    status: str = DRAFT
    meeting: str | None = None
    #: Onderdelen die de ander heeft uitgezet bij het akkoord.
    trimmed: set[str] = field(default_factory=set)

    @property
    def is_open(self) -> bool:
        """Zijn de cijfers nu voor beide kanten zichtbaar?"""
        return self.status in (SHARED, PLANNED)

    @property
    def is_running(self) -> bool:
        """Loopt er iets waar de ander van weet?"""
        return self.status == SENT or self.is_open

    @property
    def problem(self) -> str | None:
        """Wat er nog mist om te versturen, in gewone taal."""
        if self.partner is None:
            return "Kies eerst een hogeschool."
        if not self.items:
            return "Kies minstens één onderdeel om te delen."
        if not self.question.strip():
            return "Schrijf een korte vraag. Dan weet de ander waarom je het vraagt."
        return None

    def send(self) -> bool:
        """Verstuur het verzoek."""
        if self.status != DRAFT or self.problem:
            return False
        self.question = self.question.strip()[:MAX_QUESTION]
        self.status = SENT
        return True

    def withdraw(self) -> bool:
        """Trek een onbeantwoord verzoek in; je keuzes blijven staan."""
        if self.status != SENT:
            return False
        self.status = DRAFT
        return True

    def accept(self, items: set[str]) -> bool:
        """De ander gaat akkoord, eventueel met minder onderdelen.

        Args:
            items: Wat de ander wil delen. Meer dan gevraagd kan niet.
        """
        agreed = self.items & items
        if self.status != SENT or not agreed:
            return False
        self.trimmed = self.items - agreed
        self.items = agreed
        self.status = SHARED
        return True

    def decline(self) -> bool:
        """De ander doet nu niet mee."""
        if self.status != SENT:
            return False
        self.status = DECLINED
        return True

    def plan(self, slot: str) -> bool:
        """Leg een gesprek vast."""
        if self.status != SHARED or slot not in SLOTS:
            return False
        self.meeting = slot
        self.status = PLANNED
        return True

    def stop(self) -> bool:
        """Stop met delen; dat mag elk van beiden op elk moment."""
        if not self.is_open:
            return False
        self.status = STOPPED
        return True

    def visible_figures(self, programme: Programme) -> tuple[Figures, Figures] | None:
        """Beide cijfers, of ``None`` zolang er geen akkoord is."""
        if not self.is_open or self.partner is None:
            return None
        return own_figures(programme), partner_figures(programme, self.partner)


def conclusion(mine: Figures, theirs: Figures, items: set[str]) -> str:
    """De uitkomst van de vergelijking in één zin, alleen op basis van wat gedeeld is."""
    margin = data.IN_LINE_MARGIN
    intake_same = abs(mine.growth - theirs.growth) <= margin
    applicants_same = abs(mine.applicant_growth - theirs.applicant_growth) <= margin
    if INTAKE in items and APPLICANTS in items:
        if intake_same:
            return "Jullie verwachten ongeveer hetzelfde"
        if applicants_same:
            return "Het verschil ontstaat ná het aanmelden"
        same_way = (mine.growth > theirs.growth) == (
            mine.applicant_growth > theirs.applicant_growth
        )
        if same_way:
            return "Het verschil zit al in de aanmeldingen"
        return "Aanmeldingen en prognose wijzen elk een andere kant op"
    if INTAKE in items:
        return (
            "Jullie verwachten ongeveer hetzelfde"
            if intake_same
            else "Jullie verwachten een andere instroom"
        )
    if APPLICANTS in items:
        return (
            "Jullie aanmeldingen lopen gelijk op"
            if applicants_same
            else "Jullie aanmeldingen lopen uiteen"
        )
    return "Jullie delen wat je doet, geen cijfers"


def talking_points(mine: Figures, theirs: Figures, items: set[str]) -> list[str]:
    """Twee vragen voor het gesprek, naast de vraag uit het verzoek."""
    points = []
    if INTAKE in items and abs(mine.growth - theirs.growth) > data.IN_LINE_MARGIN:
        points.append("Wat doet de een dat de ander nog niet heeft geprobeerd?")
    elif INTAKE in items:
        points.append("Zien jullie dezelfde oorzaak, en kun je die samen aanpakken?")
    else:
        points.append("Welk cijfer mist nog om elkaar echt te kunnen helpen?")
    points.append("Wat spreken we af, en wanneer kijken we of het werkt?")
    return points


def summary(mine: Figures, theirs: Figures, items: set[str]) -> list[tuple[str, int, int]]:
    """Groeicijfers naast elkaar: (omschrijving, Hogeschool A, de ander)."""
    rows = []
    if APPLICANTS in items:
        rows.append(("Aanmeldingen", mine.applicant_growth, theirs.applicant_growth))
    if INTAKE in items:
        rows.append(("Verwachte instroom", mine.growth, theirs.growth))
    return rows

