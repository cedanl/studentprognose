"""Toepassingen op de startpagina, elk met een klein uitgewerkt voorbeeld.

De cijfers zijn verzonnen; dat staat er in de GUI ook bij. Elk voorbeeld noemt wat de tool
niet doet, zodat niemand er te veel van verwacht.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class UseCase:
    """Eén toepassing.

    Attributes:
        icon: Icoonnaam.
        title: Korte naam.
        summary: Eén zin op de kaart.
        illustration: Bestand in ``gui/assets/illustraties``.
        situation: De situatie in het voorbeeld.
        figures: ``(getal, bijschrift)``; het laatste getal krijgt nadruk.
        use: Wat je met de prognose doet.
        limit: Wat de tool niet doet.
        bars: ``(naam, aantal)`` voor een staafgrafiek; de laatste is de prognose.
    """

    icon: str
    title: str
    summary: str
    illustration: str
    situation: str
    figures: tuple[tuple[str, str], ...]
    use: str
    limit: str
    bars: tuple[tuple[str, int], ...] = ()


USE_CASES: list[UseCase] = [
    UseCase(
        icon="account_balance",
        title="Begroting",
        summary="Stuur je begroting bij terwijl het nog kan, maanden voor de studenten er zijn.",
        illustration="financien-analyse.svg",
        situation="Het is februari. Vorig jaar begonnen er 362 studenten. Houd je dat aan, "
        "of reken je op meer?",
        figures=(("362", "vorig jaar"), ("350–450", "marge"), ("400", "prognose")),
        use="Reken je begroting drie keer door: met de onderkant van de marge, de prognose en "
        "de bovenkant. Dan weet je vooraf wat een mee- of tegenvaller kost.",
        limit="De tool voorspelt aantallen, geen geld. De bedragen per student vul je zelf in.",
    ),
    UseCase(
        icon="groups",
        title="Capaciteit",
        summary="Plan docenten en zalen op tijd, en zie vroeg of je tekortkomt.",
        illustration="schoolgebouw.svg",
        situation="Een opleiding verwacht 400 eerstejaars, met een marge van 350 tot 450. Per "
        "25 studenten is één voltijds docent nodig. Er zijn er nu 14.",
        figures=(("14", "docenten nu"), ("14–18", "nodig volgens de marge"), ("16", "nodig volgens de prognose")),
        use="Je weet nu al dat je waarschijnlijk twee docenten extra zoekt, en in het "
        "drukste geval vier. In de zomer is dat veel lastiger te regelen.",
        limit="De tool telt alleen studenten die beginnen, niet hoeveel er later stoppen.",
    ),
    UseCase(
        icon="lock",
        title="Numerus fixus",
        summary="Zie vroeg of het aantal aanmeldingen past bij het aantal plaatsen.",
        illustration="kalender.svg",
        situation="Er zijn 350 plaatsen en 520 aanmeldingen. In eerdere jaren begon ongeveer "
        "67 procent van de mensen die zich op dit moment hadden aangemeld.",
        figures=(("350", "plaatsen"), ("320–376", "marge"), ("348", "prognose")),
        use="De prognose past net, maar de bovenkant van de marge niet. Bespreek dus vooraf wat "
        "je doet als er meer studenten komen dan er plaatsen zijn.",
        limit="De tool bepaalt geen selectiegrens. Hoeveel plaatsen je aanbiedt, blijft een "
        "besluit van je instelling.",
    ),
    UseCase(
        icon="trending_down",
        title="Dalende instroom",
        summary="Zie een dalende opleiding eerder aankomen, zodat je nog iets kunt doen.",
        illustration="verrekijker.svg",
        situation="De instroom van een opleiding daalt al jaren langzaam. Zet de prognose van "
        "dit jaar achter de rij en je ziet in februari al of de daling doorzet.",
        figures=(),
        bars=(("2021", 312), ("2022", 298), ("2023", 271), ("2024", 244), ("Prognose", 218)),
        use="Je hebt zeven maanden om in gesprek te gaan met de opleiding, in plaats van dat je "
        "het in oktober bij de telling ontdekt.",
        limit="De tool stuurt geen waarschuwing en vertelt niet waarom de instroom daalt. Dat "
        "zoek je zelf uit.",
    ),
    UseCase(
        icon="fact_check",
        title="Verantwoording",
        summary="Onderbouw je verwachting in een jaarplan of bij een visitatie.",
        illustration="scan-vergrootglas.svg",
        situation="In een jaarplan staat dat een opleiding naar 400 studenten groeit. De vraag "
        "is dan altijd: waar baseer je dat op?",
        figures=(("350–450", "marge"), ("400", "prognose")),
        use="Laat de prognose zien, met de marge en met hoe ver het model er in eerdere jaren "
        "naast zat. Dat laatste vind je bij Benchmark.",
        limit="De prognose is één bron naast andere. Hij zegt niets over de kwaliteit van het "
        "onderwijs.",
    ),
    UseCase(
        icon="chat",
        title="Gesprek met de opleiding",
        summary="Neem per opleiding één A4 mee met de prognose, de marge en het verloop.",
        illustration="gesprek.svg",
        situation="Een opleidingsmanager herkent het beeld niet: er was net een drukbezochte "
        "open dag.",
        figures=(("1 A4", "per opleiding, om af te drukken"),),
        use="Leg het A4 naast wat de opleiding zelf weet. Een nieuwe campagne of een andere "
        "selectie ziet het model niet, de opleiding wel.",
        limit="De tool past de prognose niet aan op zulke kennis. Spreek samen af hoe je die "
        "meeweegt.",
    ),
]
