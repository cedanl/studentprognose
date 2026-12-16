# Foutmeldingen delen

Studentprognose draait lokaal, op je eigen machine. Loopt de tool vast, dan weten wij (CEDA) dat alleen als iemand het meldt. Daarom kun je ervoor kiezen om bij een crash automatisch een **technische foutmelding** te sturen naar de GlitchTip-dienst van CEDA. Dat gebeurt **alleen met je toestemming**. Zonder keuze wordt er niets verstuurd.

## Wat wordt wel en niet verstuurd?

| Wel | Niet |
|---|---|
| Het type fout (bijv. `ValueError`) | Je data of de inhoud van je bestanden |
| Een opgeschoonde foutmelding: waarden tussen aanhalingstekens, getallen, paden en e-mailadressen zijn vervangen door `<waarde>`, `<getal>`, `<pad>` en `<e-mail>` | Studentgegevens of andere persoonsgegevens |
| De plek in de code: bestand binnen het pakket (bijv. `studentprognose/data/loader.py`), functie en regelnummer | Volledige bestandspaden, je gebruikersnaam of computernaam |
| De versie van studentprognose en van Python | Waarden van variabelen op het moment van de fout |
| Het onderdeel (`cli` of `gui`) en het besturingssysteem (bijv. `Linux`) | Je IP-adres en de lijst met geïnstalleerde pakketten |

Een melding gaat alleen uit bij een **onverwachte fout** (een crash met een traceback). Een gewone, verwachte stop, zoals een validatiefout in je inputdata of een ontbrekend bestand dat de tool zelf netjes meldt, wordt niet verstuurd.

## IP-adres

Studentprognose zet je IP-adres niet in de melding. De ontvangende server ziet het wel bij het verbinden, zoals bij elke internetverbinding. GlitchTip voegt dat adres standaard zelf aan een melding toe. Of het daar wordt bewaard, hangt dus af van de instellingen van de GlitchTip-server, niet van studentprognose.

## Toestemming geven of intrekken

Je keuze geldt **per project** en staat in `configuration/configuration.json` onder `error_reporting.consent`. De CLI en de GUI gebruiken dezelfde keuze.

**In de terminal** vraagt studentprognose het één keer: bij `studentprognose init` of bij de eerste run in een project zonder keuze. Een leeg antwoord telt als nee. Later aanpassen kan altijd:

```bash
studentprognose --foutmeldingen aan      # toestemming geven
studentprognose --foutmeldingen uit      # toestemming intrekken
studentprognose --foutmeldingen status   # huidige keuze tonen
```

**In de grafische interface** verschijnt de vraag zolang je nog geen keuze hebt gemaakt, nog vóór je een project kiest. Na ja of nee komt hij niet meer terug. Je antwoord geldt voor het actieve project en wordt overgenomen in elk project dat je opent of aanmaakt en nog geen keuze heeft. Daarna zet je het aan of uit met de schakelaar **Foutmeldingen delen** linksonder in de zijbalk; de **i**-knop ernaast opent de uitleg opnieuw. Die geldt voor het actieve project en voor projecten die je daarna opent zonder eigen keuze.

**Geautomatiseerde runs** (cron, taakplanner, notebooks, CI, of een run met `--yes`) vragen nooit iets en versturen nooit iets, tenzij `"consent": true` vooraf in de configuratie staat.

## Hoe betrouwbaar is het?

- Verzenden mag een run nooit ophouden: na maximaal 2 seconden gaat de tool door, ook als de server niet bereikbaar is.
- Een mislukte verzending geeft zelf geen fout; je ziet gewoon de oorspronkelijke foutmelding.
- Is er een melding verstuurd, dan zegt de tool dat in de terminal.

## Ontvanger

Meldingen gaan naar de GlitchTip-dienst van CEDA op het SURF Developer Platform (nu de testomgeving `glitchtip.playground.sdp.surf.nl`). Het ontvangstadres (de DSN) staat in de code van studentprognose, niet in je configuratie. Verandert het adres, dan komt dat met een nieuwe versie, voor alle projecten tegelijk. De DSN is een sleutel waarmee je alleen meldingen kunt *insturen*; lezen kan er niet mee. Daarom mag hij, zoals gebruikelijk bij foutregistratie, openbaar zijn.
