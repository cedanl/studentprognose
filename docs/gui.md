# Grafische interface

Naast de opdrachtregel (CLI) heeft studentprognose een optionele **grafische
interface**: een webapp waarmee je een project opzet, de configuratie
instelt en voorspellingen draait zonder de terminal te hoeven gebruiken.

De GUI is een *schil* rond de CLI. Ze bevat geen eigen modellogica: elke actie
bouwt hetzelfde `studentprognose`-commando dat je ook zelf zou typen en voert dat
uit. Alles wat in de GUI kan, kan dus ook op de opdrachtregel — en omgekeerd.

Je draait de interface lokaal op je eigen computer, of je gebruikt een
[gehoste versie](#gehoste-versie-webapp) in de browser.

<figure class="app-preview">
  <div class="app-preview__chrome">
    <span class="app-preview__dot app-preview__dot--red"></span>
    <span class="app-preview__dot app-preview__dot--yellow"></span>
    <span class="app-preview__dot app-preview__dot--green"></span>
    <span class="app-preview__bar">localhost:8080</span>
  </div>
  <video autoplay muted loop playsinline controls preload="metadata" poster="assets/studentprognose-walkthrough.gif" aria-label="Walkthrough van de grafische interface: van startpagina naar project, configuratie, uitvoeren en resultaten">
    <source src="assets/studentprognose-walkthrough.mp4" type="video/mp4">
    <img src="assets/studentprognose-walkthrough.gif" alt="Walkthrough van de grafische interface">
  </video>
  <figcaption>Van startpagina tot prognose — de vier stappen in de grafische interface.</figcaption>
</figure>

## Installeren en starten

De interface gebruikt [NiceGUI](https://nicegui.io/), een optionele
afhankelijkheid. Installeer die met de `gui`-extra en start de app:

```bash
uv run --extra gui python -m gui
```

Open daarna [http://localhost:8080](http://localhost:8080) in je browser.

!!! note "Optioneel, draait vanuit de broncode"
    NiceGUI is niet nodig om de CLI te draaien; de `gui`-extra installeert het
    alleen wanneer je die expliciet meegeeft. De interface zelf draai je vanuit
    een clone van de repository (`git clone` + `uv run --extra gui python -m gui`)
    — ze wordt niet meegeleverd in het PyPI-pakket.

## Direct proberen (demo)

De grafiek op de startpagina laat met verzonnen cijfers zien hoe de marge smaller
wordt van oktober tot september. Beweeg of sleep over de grafiek, of gebruik de
pijltjestoetsen, om per maand de prognose en de marge te zien.

Op de startpagina staat een knop **"Probeer direct met demodata"**. Die zet
automatisch een tijdelijk project op, downloadt de demodataset en draait het
CWF-model voor collegejaar 2024, voor de even weken van week 2 tot en met 22.
Je volgt de voortgang live, per voorspelde week, en komt daarna vanzelf op
*Resultaten*. Daar kun je het seizoen afspelen en zie je de prognose
verschuiven en de marge smaller worden. Vroeg in het jaar zijn de meeste labels
Oranje en Rood; later komt er meer Groen bij.

Voor de snelheid beperkt de demo zich tot een deel van de opleidingen (Master,
Niet-EER). Hij rekent elf weken tegelijk uit omdat dat nauwelijks langer duurt
dan één week: de meeste tijd zit in het voorbewerken van de data.

Onderaan de resultaten van de demo staan drie vervolgstappen: een jaar voorspellen
dat nog loopt (2026, week 6, 10, 14 en 18 staan dan klaar op *Uitvoeren*), het
filter aanpassen, of een project opzetten met je eigen data.

Tijdens het downloaden zie je hoeveel procent binnen is. Lukt de download niet
(bijvoorbeeld door een trage of wegvallende verbinding), dan stopt hij na hooguit
vijf minuten met een duidelijke melding en een knop terug naar de startpagina.
Daar kun je het opnieuw proberen of meteen een project opzetten met je eigen
bestanden.

## Zo werkt de interface

De interface leidt je langs vier stappen, in volgorde:

1. **Project** — kies of maak een projectmap met de juiste structuur. Je kunt
   hier optioneel de demodataset downloaden om het model direct te proberen.
   Elke uploadzone toont een **"Bron"**-strip die aangeeft waar je het bestand
   vandaan haalt: telbestanden komen van **Studielink** (op te vragen bij je
   Studielink-aansluitpunt of -beheerder, met een link naar de
   leveringsspecificatie), en het oktober-bestand komt uit je **eigen
   instelling** (het studentinformatiesysteem of datawarehouse). Onderaan de uploadzone
   staat daarnaast een klikbare link **"Verwacht formaat"**: klik die uit om een
   tabel te zien met verwachte kolomnamen, beschrijvingen en voorbeeldwaarden.
2. **Configuratie** — kies je instelling en stel de modelparameters in. Op het
   tabblad **Geavanceerd** bepaal je onder *Filteren* op welke opleidingen,
   herkomst en examentypes je draait. Wijzigingen worden kort na het typen
   automatisch bewaard; met **"Volgende"** sla je expliciet op en ga je door naar
   de volgende stap.
3. **Uitvoeren** — start de voorspelling en volg de voortgang live. De
   technische log staat ingeklapt onder de voortgang en opent vanzelf als een run
   mislukt.
4. **Resultaten** — bekijk een overzicht van de voorspellingen.

!!! warning "Kies je instelling"
    Telbestanden van Studielink bevatten vaak meerdere instellingen. Kies op het
    tabblad **Basis** onder *Jouw instelling* je eigen universiteit of hogeschool.
    Je kiest er precies één, op naam (bijv. *Universiteit van Amsterdam*); je kunt
    in de lijst typen om te zoeken. In de configuratie wordt de bijbehorende
    Brincode opgeslagen (`institution_filter: ["21PK"]`). De namen komen uit de
    openbare DUO-lijst *Instellingen hbo en wo*; staat een code daar niet in, dan
    zie je de code zelf. Heb je nog geen telbestanden geüpload, dan kies je uit
    alle instellingen in die DUO-lijst. Wil je meerdere instellingen samen
    voorspellen, gebruik dan de CLI (`--institution`) of het JSON-tabblad.
    Laat je dit leeg, dan telt de prognose **alle** instellingen in je
    telbestanden bij elkaar op. De **Uitvoeren**-pagina toont bovenaan altijd
    voor welke instelling je voorspelt, met een waarschuwing als er geen is
    gekozen.

In stap 1 kies je ook de **modus**. *CWF* staat bovenaan als aanbevolen
hoofdkeuze en is de standaard. *Cumulatief*, *Individueel* en *Beide* staan
daaronder gedempt als **legacy-modi**: je kunt ze nog kiezen (bijvoorbeeld om met
eerdere prognoses te vergelijken), maar voor een nieuwe prognose is CWF het
uitgangspunt. De modus bepaalt welke bestanden je moet uploaden. Voor *CWF* zijn dat de
telbestanden en het oktober-bestand; individuele aanmelddata is niet nodig. Op de
**Uitvoeren**-pagina zie je deze keuze terug in het veld *Dataset*
(*CWF* = `-d cwf`). Dat veld kun je daar niet wijzigen: de modus kies je op één
plek, in de wizard, zodat hij altijd past bij de bestanden die je hebt
geüpload. Met **Wijzigen** ga je terug naar de modus-keuze. Kies je niets, dan
staat de modus op *CWF*. De **Resultaten**-pagina toont elke opleiding als **naam (code)**, bijv. `B Psychologie (56604)` — zie [Opleidingsnamen](je-data-voorbereiden.md#opleidingsnamen) voor waar de naam vandaan komt. Bij een CWF-run toont de **Resultaten**-pagina per opleiding
ook het predictie-interval en het betrouwbaarheidslabel (Groen/Oranje/Rood). Zie
[Resultaten bekijken](#resultaten-bekijken) voor wat je op die pagina kunt doen.

De zijbalk toont de stappen in volgorde. Een **vinkje** betekent dat een stap is
afgerond: *Project* na het aanmaken, *Configuratie* nadat je hebt opgeslagen, en
*Uitvoeren* en *Resultaten* zodra er een voorspelling is gedraaid. Je kunt altijd
direct naar een andere stap springen. Stappen die een project vereisen zijn
uitgeschakeld tot je er een hebt gekozen, zodat je nooit vastloopt. Bovenaan de
zijbalk staat welk project open is. Op een smal scherm open je de zijbalk met de
menuknop linksboven.

Er kan maar één project tegelijk actief zijn. Staat er een project open, dan toont
de startpagina **"Bekijk resultaten"** of **"Ga verder"** in plaats van de
demoknop. Met **"Opnieuw beginnen"** sluit je het project en start je de demo of
een eigen project. Om dezelfde reden ligt in stap 1 (**"Project"**) de projectmap
vast nadat je die hebt aangemaakt: de mapkiezer verdwijnt, maar je kunt er nog wél
je modus kiezen en databestanden uploaden of vervangen. Een andere projectmap
kiezen doe je via de knop **"Reset"** rechtsboven.

Op de **Uitvoeren**-pagina toont de kaart **Van welke jaren leert het model?** hoe je jaren
verdeeld worden over traindata, backtest en prognose. Het traindata-bereik is
geen vaste waarde maar wordt automatisch afgeleid uit je eigen data: het is de
**overlap tussen de jaren in je telbestanden en die in het oktober-bestand** —
de jaren waarvoor zowel aanmeld- als realisatiecijfers bestaan. De ondergrens
`min_training_year` uit de configuratie geldt daarbij als vloer. Een bijschrift
onder de kaart benoemt het gedetecteerde bereik expliciet (bijv. *"Traindata-bereik
2020–2025, afgeleid uit de overlap …"*). Zolang je nog geen telbestanden én
oktober-bestand hebt geüpload, valt de kaart terug op een generiek bereik en
meldt het bijschrift dat expliciet. De backtest-jaren (via *Jaren overslaan*)
worden uit de staart van dit bereik gehaald, zodat er altijd realisatiedata is om
tegen af te zetten; de training reikt nooit voorbij het laatste overlap-jaar.

Ditzelfde overlap-bereik bepaalt welke jaren je kunt **uitsluiten** van de
training. In de configuratie (tab **Geavanceerd** → *Uitsluitingsregels*) biedt
de keuzelijst *Jaar toevoegen* uitsluitend de jaren aan die daadwerkelijk in de
trainingsdata zitten — de overlap tussen tel- en oktober-jaren, begrensd door
`min_training_year`. Zo kun je geen jaar buiten je data kiezen (een jaar zonder
tel- óf oktober-data zit sowieso niet in de training, dus uitsluiten heeft daar
geen effect). Ook de snelknop *COVID-jaren uitsluiten* verschijnt alleen als je
data 2020 of 2021 dekt. Zolang je nog geen tel- én oktober-bestand hebt
geüpload, is er geen bereik bekend en meldt de sectie dat je die bestanden eerst
moet uploaden.

Instellingen die je zelden nodig hebt (*Jaren overslaan*, de ETL overslaan,
waarschuwingen onderdrukken en het commando dat de GUI uitvoert) staan ingeklapt
onder **Meer opties**.

De **Uitvoeren**-pagina voorkomt combinaties die de pipeline niet kan draaien,
zodat je niet pas na een mislukte run ontdekt dat iets niet kan:

- Bij dataset **CWF** staat *Jaren overslaan* vast op 0: het CWF-model kent
  geen backtest.
- Het **cohort** staat vast op *Eerstejaars*; er is geen keuzelijst. Voor
  hogerejaars of volume gebruik je de CLI (`-sy h` / `-sy v`).

Er is geen vinkje voor de validatieprompt: de GUI draait altijd met `--yes`,
omdat ze geen vragen kan beantwoorden terwijl de pipeline loopt. Gevonden
datakwaliteitsproblemen staan in het logboek van de run (zie
[Validatie](validatie.md)). Problemen die vanaf de opdrachtregel de run zouden
stoppen of om bevestiging zouden vragen, toont de GUI na afloop ook in een
oranje waarschuwingsbanner, zodat een geslaagde run nooit stil over slechte data
heen stapt. Het vinkje *Waarschuwingen onderdrukken* verbergt die banner niet. Een run die mislukt of die je met **Stop** afbreekt,
laat de resultaten van je vorige geslaagde run intact. Een gestopte run heet
daarom ook *Gestopt* en niet *Mislukt*.

Elke run via de GUI maakt ook de interactieve dashboards (de GUI geeft altijd
`--dashboard` mee; op de opdrachtregel blijft dat een keuze). Op de
**Resultaten**-pagina openen knoppen ze in een nieuw tabblad: de pagina van het
model en het eindoverzicht (zie
[Output begrijpen](output-begrijpen.md#interactief-dashboard)). Omdat elke run
ze opnieuw maakt, horen ze altijd bij je laatste voorspelling.

Die uitsluiting is ook zichtbaar op het moment dat je de voorspelling start:
bovenaan de **Uitvoeren**-pagina staat dan een uitklapbare sectie **"Uitgesloten
jaren"** met de actieve jaren en een link terug naar de configuratie om ze te
wijzigen. Zijn er geen jaren uitgesloten, dan staat dat onder *Meer opties*. In de kaart *Van welke jaren leert het model?* eronder krijgen
uitgesloten jaren die binnen het traindata-bereik vallen bovendien een
gearceerde markering op de tijdlijn, zodat je vóór het starten van een run in
één oogopslag ziet welke jaren buiten de training vallen.

In dezelfde tab **Geavanceerd** kun je op twee plekken een opleiding kiezen via
een **zoekbare keuzelijst op Isatcode**. Bij *Filteren → Opleidingen* en bij
*Numerus fixus → Programmasleutel* toont de lijst de opleidingen die in je
geüploade data voorkomen — al vóór de eerste run, gelezen uit het
oktober-bestand en de telbestanden (aangevuld met de bewerkte bestanden zodra
die er zijn). Typ een **Isatcode** of een **opleidingsnaam** om te zoeken. Waar
de naam bekend is staat die achter de code — bijv. `56604 — B Psychologie`. De
naam komt eerst uit je eigen bestanden (oktober-bestand, telbestanden); heeft een
code daar geen naam, dan staat er de officiële DUO-naam
([Opleidingsnamen](je-data-voorbereiden.md#opleidingsnamen)). De opgeslagen waarde is altijd de
**Isatcode**,
zodat de sleutel op het cumulatieve spoor aangrijpt. Staat een opleiding niet in
de lijst, dan kun je de Isatcode ook handmatig typen en toevoegen. De
filter-keuzelijst laat meerdere opleidingen tegelijk toe; de
numerus-fixus-keuzelijst kiest er één per rij.

De tab **Geavanceerd** bevat verder kaarten voor secties die eerder alleen via
het JSON-tabblad te bewerken waren:

- **Modelkeuze** bevat naast de drie modelkeuzes ook het **vroegste
  trainingsjaar** (`min_training_year`) — de ondergrens voor het
  traindata-bereik dat de Uitvoeren-pagina hierboven beschrijft.
- **CWF-model** bewerkt de belangrijkste parameters van het CWF-model
  (`model_config.cwf_params`): de betrouwbaarheid en minimale breedte van het
  interval, de shrinkage naar vergelijkbare opleidingen, de recency-alpha, de
  drempels van het betrouwbaarheidslabel, het eerste trainingsjaar en het
  verdelen van herkomst *Onbekend*. De overige CWF-parameters (bijv.
  `predefined_priors` en `year_weight_overrides`) staan in het tabblad **JSON**.
  Ongeldige waarden worden bij het opslaan geweigerd met een melding.
- **Ensemble-uitzondering** (`ensemble_override_cumulative`) en **Uitgesloten
  van combined-modus** (`exclude_from_combined`) gebruiken dezelfde zoekbare
  opleiding-keuzelijst als *Filteren* en *Numerus fixus*, met dit verschil: je
  kunt hier zowel een Isatcode als een vrij getypte opleidingsnaam invoeren,
  omdat deze twee secties historisch op de leesbare naam kunnen keyen (zie
  [Configuratie → `ensemble_override_cumulative`](configuratie.md#ensemble_override_cumulative-ensemble-uitzondering-per-opleiding)).
- **Validatie — telbestand** stelt de datakwaliteitscontrole in die vóór de
  pipeline start draait: het scheidingsteken, de kolom waarop validatiefouten
  worden gegroepeerd, de toegestane herkomstcodes en de verplichte kolommen.
  De kop toont het ingestelde scheidingsteken (bijv. *komma* voor een
  SQL-export, *puntkomma* voor het legacy Studielink-formaat). Zonder deze kaart gebruikte de GUI altijd de ingebouwde package-defaults en
  negeerde ze een eventueel `validation`-blok in je `configuration.json`.
  Toegestane herkomstcodes en verplichte kolommen bewerk je als een lijst
  chips: typ een waarde en klik *Toevoegen*, of klik de **×** op een chip om
  hem te verwijderen.

Het tabblad **JSON** toont niet alleen je volledige configuratie als
doorzoekbare boom, maar is ook **direct bewerkbaar** — inclusief secties zonder
eigen formulierkaart (bijv. `model_features`, `columns`, `cumulative_input`).
Wijzig de boom of schakel naar de code-weergave, en klik **"Opslaan vanuit
JSON"** om weg te schrijven naar `configuration.json`. Dezelfde validatie als
de andere tabbladen geldt hier ook (bijv. moeten de ensemble-gewichten per
groep optellen tot 1,0): bij een fout verschijnt een melding onder de
JSON-boom en wordt er niets opgeslagen. Na een geslaagde opslag herlaadt de
pagina, zodat de tabbladen Basis en Geavanceerd de nieuwe waarden tonen.
Bewerk daarom niet gelijktijdig in de JSON-tab en de andere tabbladen — wat je
laatst opslaat wint.

Naast de vier stappen is er een **Benchmark & tune**-tab: vergelijk alternatieve
modellen (met de winnaar gemarkeerd) en stem hyperparameters af, waarna je de
gevonden parameters met één klik naar de configuratie kopieert. Kies je bij de
benchmark de dataset *CWF*, dan draait een backtest van het CWF-model per
afgerond collegejaar en zet de tabel het CWF-model af tegen de naïeve
voorspelling (instroom van vorig jaar).

De pagina **Methodologie** (via de startpagina) beschrijft alle vier de sporen en
toont ze in een bewegend schema. Het CWF-model staat bovenaan, omdat dat het
aanbevolen model is.

## Resultaten bekijken

**Kies jaar en week.** De pagina opent met het laatste jaar en de laatste week
daarvan. Bevat je run meerdere weken, dan loop je er met de **weekschuif**
doorheen, of je speelt het seizoen af met de knop ernaast. Alle cijfers, grafieken
en tabelrijen gaan over die ene week: voorspellingen uit verschillende weken gaan
over dezelfde studenten en mag je dus niet optellen.

**Totale voorspelling.** Het grote getal telt alle voorspellingen van het gekozen
jaar en de gekozen week op. Is de werkelijke instroom van al die rijen bekend, dan
staat die eronder, met de afwijking. Combinaties zonder voorspelling tellen niet
mee; de pagina meldt hoeveel dat er zijn. De grafiek ernaast laat zien hoe het
totaal per week verschoof. De as begint niet bij 0, zodat verschillen tussen weken
zichtbaar zijn; lees dus de getallen, niet alleen de helling.

Er staat bewust geen marge bij het totaal: de intervallen gelden per opleiding ×
herkomst × examentype en zijn niet op te tellen. In plaats daarvan zie je de
**marge bij een doorsnee opleiding**: de mediaan van de breedte van het interval,
als deel van de prognose. Bij 41% is het interval van een opleiding met 100
voorspelde studenten dus ongeveer 41 studenten breed.

**Betrouwbaarheid.** De balk telt hoeveel opleidingen het label Groen, Oranje en
Rood hebben in de gekozen week.

**Grafiek per opleiding.** De grafiek toont de grootste twaalf opleidingen uit je
selectie: de prognose (blauwe stip), het interval (balk in de kleur van het label)
en, als die bekend is, de werkelijke instroom (oranje ruit). Ligt de ruit buiten de
balk, dan viel de uitkomst buiten het interval. De volgorde en de as blijven
gelijk als je van week wisselt, zodat je de beweging per opleiding kunt volgen.

**Zoeken en filteren.** Zoek op naam of code en filter op herkomst, examentype en,
bij een CWF-run, het label. Onder de filters staan het aantal rijen en het totaal
van je selectie. De filters gelden voor de grafiek per opleiding en de tabel, niet
voor het totaal bovenaan.

**Uitleg bij de tabel.** Het blok *Hoe lees je de marge, het label en de MAPE?* legt het label, het
interval en de MAPE uit, met de grenzen uit jouw configuratie. Label en MAPE kunnen
een andere kleur hebben: het label zegt **vooraf** hoe zeker de voorspelling is, de
MAPE **achteraf** hoe goed hij was.

**Zijpaneel.** Klik op een opleiding, in de grafiek of in de tabel, voor:

- de voorspelling, de werkelijke instroom en het interval, en bij meerdere weken
  het verloop daarvan;
- een toelichting op het label. De uitvoer bevat wel de vulgraad, maar niet de
  fouten uit eerdere jaren. Ligt het niet aan de vulgraad, dan noemt de toelichting
  daarom de redenen die overblijven. Bij een voorspelling van 0 studenten is het
  label altijd Rood. Zie
  [Betrouwbaarheidslabel](methodologie/cwf.md#betrouwbaarheidslabel) voor de regels;
- het **aanmeldverloop**: de gewogen vooraanmelders plus inschrijvingen per week,
  met hooguit drie eerdere jaren ter vergelijking. Dat is ook waar het model mee
  rekent: na de aanmelddeadline worden vooraanmelders inschrijvingen. Ontbreken
  inschrijvingen in je data, dan daalt de lijn in de late weken. De stippellijn is de voorspelweek; wat erna komt,
  kende het model nog niet. Het verloop komt uit de huidige invoerbestanden van je
  project. Heb je die na de run vervangen, dan kan het afwijken van wat het model
  zag. Bij een project zonder cumulatief invoerbestand is er geen verloop.

**Download uitkomsten** geeft een zip met alle uitvoer van het project: de
Excel-bestanden en de dashboards.

## Gehoste versie (webapp)

De interface kan ook op een server draaien, bijvoorbeeld op het SDP. Je opent
hem dan gewoon in je browser, zonder iets te installeren. Dat is handig voor
een workshop of als je geen Python-omgeving hebt. Het is dezelfde app als de
lokale versie; alleen een paar dingen werken anders.

### Zo kom je erbij

Je krijgt een webadres van de organisatie die de server beheert. Open het en
je ziet direct de startpagina: **je hoeft niet in te loggen**. Je browser
krijgt bij het eerste bezoek automatisch een eigen werkruimte.

Die werkruimte hoort bij **deze browser op deze computer**. Kom je later
terug in dezelfde browser, dan staat je project er nog (tot de bewaartermijn
van standaard 7 dagen na je laatste bezoek). Wis je je cookies,
gebruik je een privévenster of een andere browser, dan begin je met een lege
werkruimte. Je oude project kun je dan niet meer openen; het wordt na de
bewaartermijn opgeruimd.

Rechtsboven staat een rond persoonsicoon. Daar lees je hoe je werkruimte
werkt en kun je **al je data verwijderen**.

!!! note "Met inloggen"
    De beheerder kan inloggen aanzetten (zie [Beheer](#beheer-van-de-gehoste-versie)).
    Je krijgt dan een gebruikersnaam en wachtwoord, en je projecten horen bij
    je account in plaats van bij je browser: je vindt ze terug op elke
    computer. Zonder inloggen kom je dan nergens bij, ook niet bij de
    dashboards of het uploaden. In het persoonsmenu staat dan ook
    **Uitloggen**. Een sessie blijft standaard twaalf uur geldig.

### Wat er met je data gebeurt

- **Alleen jij ziet je projecten.** Iedere werkruimte heeft een eigen
  opslagplek op de server. Andere gebruikers zien je project, configuratie en
  resultaten niet, ook niet als ze op hetzelfde moment werken. De sleutel van
  je werkruimte staat in een cookie die de server heeft ondertekend; die kan
  niemand namaken om bij jouw werkruimte te komen.
- **Bestanden komen alleen binnen via uploaden.** De knop *Bladeren* uit de
  lokale versie bestaat hier niet: die zou de mappen van de server tonen, niet
  die van jouw computer. In stap 1 kies je een **nieuw project** of ga je verder
  met een **eerder project van jezelf**.
- **Een upload heeft een maximale grootte** (standaard 100 MB per bestand).
- **Projecten worden automatisch opgeruimd.** Een project dat je een tijd niet
  hebt geopend of gewijzigd (standaard 7 dagen), verwijdert de server, inclusief uploads,
  uitkomsten en dashboards. Wat je wilt bewaren, download je op de pagina
  **Resultaten** met **Download uitkomsten**: een zip met de Excel-bestanden en
  de dashboards. Met *Mijn data verwijderen* wis je alles meteen zelf.
- **Foutmeldingen delen** kies je per werkruimte: jouw keuze geldt niet voor
  anderen.

!!! warning "Gebruik geen echte studentgegevens"
    Upload in de gehoste versie alleen de demodata of je eigen synthetische
    data, tenzij de beheerder uitdrukkelijk heeft gemeld dat echte gegevens
    mogen. Voor echte studentgegevens zijn eerst een privacytoets (DPIA) en een
    verwerkersafspraak met de instelling nodig.

### Wachten op je beurt

Een voorspelling vraagt veel rekenkracht. Daarom draait de server maar een
beperkt aantal runs tegelijk. Starten er meer mensen tegelijk een run, dan zie
je **In de wachtrij — plek N**. Je run start vanzelf zodra er plek is; laat de
pagina daarvoor open (sluit je hem, dan verlaat je run de rij). Met **Stop**
verlaat je de rij ook. Je kunt één run
tegelijk hebben; een tweede run (bijvoorbeeld in een ander tabblad) start pas
als de eerste klaar is.

Een run mag standaard **30 minuten** duren; wachten in de rij telt niet mee. Zo
houdt een vastgelopen run de rij niet op. Duurt je run langer, dan stopt hij met
een melding en blijven je eerdere resultaten staan. Kies dan minder jaren, weken
of opleidingen, of gebruik de lokale versie: die heeft geen tijdslimiet.

### Wat er verder anders is

- Je ziet geen paden op de server, alleen de naam van je project.
- Een run gebruikt alleen bestanden uit je eigen project. Verwijst een pad in de
  configuratie naar een plek daarbuiten, dan kun je die configuratie niet
  opslaan en weigert de run met een melding.
  Gebruik paden die bij je project horen, zoals `data/input/...`.
- Eerdere runs op de pagina **Resultaten** zijn alleen je eigen runs.

## Beheer van de gehoste versie

Dit deel is voor wie de gehoste versie installeert. De app draait in een
container. Alle instellingen komen uit omgevingsvariabelen; in de repository
staan geen servergegevens of wachtwoorden.

### Container bouwen en starten

```bash
docker build --build-arg VERSION=$(git describe --tags) -t studentprognose-gui .
docker run -p 8080:8080 -v sp-data:/data \
  -e STUDENTPROGNOSE_GUI_STORAGE_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')" \
  studentprognose-gui
```

Alle gebruikersdata staat in `/data` (een volume). Het image draait niet als
root. Op `/healthz` staat een gezondheidscheck zonder inloggen en zonder
gegevens. Zet de container achter https: de sessiecookie wordt standaard
alleen over https verstuurd.

Zonder `STUDENTPROGNOSE_GUI_MODE` draait de app lokaal, precies zoals altijd
(alleen op `localhost`, zonder inloggen). Ontbreekt in hostmodus een
verplichte instelling, dan start de app niet en meldt hij wat er mist.

!!! warning "Draai één exemplaar"
    De wachtrij en de actieve projecten staan in het geheugen van de app. Draai
    daarom precies één container (op Kubernetes: één replica), niet meerdere
    naast elkaar.

### Instellingen

| Variabele | Standaard | Betekenis |
|-----------|-----------|-----------|
| `STUDENTPROGNOSE_GUI_MODE` | `local` | `hosted` zet de hostmodus aan (in het image al gezet). |
| `STUDENTPROGNOSE_GUI_DATA_DIR` | — (verplicht) | Map voor de opslag per gebruiker (in het image `/data`). |
| `STUDENTPROGNOSE_GUI_STORAGE_SECRET` | — (verplicht) | Geheime sleutel voor de sessiecookie, minstens 32 tekens. |
| `STUDENTPROGNOSE_GUI_AUTH` | `none` | `none`: geen inloggen, elke browser een eigen werkruimte. `password`: eigen inlogpagina. `header`: een proxy regelt het inloggen. |
| `STUDENTPROGNOSE_GUI_USERS_FILE` | — | Gebruikersbestand (verplicht bij `password`). |
| `STUDENTPROGNOSE_GUI_AUTH_HEADER` | `X-Forwarded-User` | Header met de gebruikersnaam (bij `header`). |
| `STUDENTPROGNOSE_GUI_PROXY_SECRET` | — | Geheim dat de proxy meestuurt in `X-Studentprognose-Proxy-Secret` (bij `header`, sterk aangeraden). |
| `STUDENTPROGNOSE_GUI_MAX_RUNS` | helft van de kernen | Maximum aantal runs tegelijk; de rest wacht. |
| `STUDENTPROGNOSE_GUI_THREADS_PER_RUN` | — | Maximum aantal rekenkernen per run. |
| `STUDENTPROGNOSE_GUI_RUN_TIMEOUT_MINUTES` | `30` | Maximale duur van één run in minuten, zonder de wachttijd in de rij. Voor een workshop met alleen demodata is `5` genoeg. |
| `STUDENTPROGNOSE_GUI_RETENTION_DAYS` | `7` | Bewaartermijn van ongebruikte projecten in dagen. |
| `STUDENTPROGNOSE_GUI_MAX_UPLOAD_MB` | `100` | Maximale grootte van één upload. |
| `STUDENTPROGNOSE_GUI_SESSION_HOURS` | `none`: bewaartermijn × 24; anders `12` | Bij `none`: hoe lang een werkruimte na het laatste bezoek aan de browser gekoppeld blijft. Bij `password`: geldigheid van een inlogsessie. |
| `STUDENTPROGNOSE_GUI_SECURE_COOKIE` | `true` | Zet alleen op `false` voor een test zonder https. |
| `STUDENTPROGNOSE_GUI_DEMO_ZIP` | — | Lokale demodata-zip, voor een server zonder internet. |
| `STUDENTPROGNOSE_GUI_HOST` / `_PORT` | `0.0.0.0` / `8080` | Adres en poort van de server. |

### Zonder of met inloggen

**Zonder inloggen (`none`, standaard).** Er is niets te beheren: elke browser
krijgt bij het eerste bezoek een eigen werkruimte. Dat past bij een workshop
met demodata. Weet wel wat je daarmee inlevert:

- iedereen met het webadres kan de app gebruiken, dus ook de server belasten
  en bestanden uploaden. Deel het adres alleen met de deelnemers en zet de
  app na afloop uit of achter inloggen;
- een werkruimte hoort bij één browser. Cookies wissen of van browser
  wisselen betekent een lege werkruimte;
- gebruik alleen demodata of synthetische data. Voor echte studentgegevens is
  inloggen nodig, naast een privacytoets (DPIA) en een verwerkersafspraak.

**Met eigen inlogpagina (`password`).** Bij `STUDENTPROGNOSE_GUI_AUTH=password` staat elke gebruiker als
`naam:hash` in het gebruikersbestand. Het bestand bevat geen wachtwoorden,
alleen hashes. Wijzigingen gelden direct, zonder herstart; een gebruiker die je
verwijdert, verliest meteen de toegang.

```bash
# Eén gebruiker toevoegen (vraagt om het wachtwoord)
python -m gui.hosting add-user /data/users.txt anna

# Dertig deelnemers voor een workshop, met willekeurige wachtwoorden
python -m gui.hosting create-users /data/users.txt 30 --prefix deelnemer > inlog.csv
```

`create-users` toont de wachtwoorden één keer (als csv). Deel ze uit en
bewaar `inlog.csv` niet langer dan nodig. Na vijf mislukte inlogpogingen is een
gebruikersnaam een minuut geblokkeerd.

**Via het platform (`header`).** Bij `STUDENTPROGNOSE_GUI_AUTH=header` doet een proxy vóór de app het inloggen
(bijvoorbeeld de inlogvoorziening van het platform) en geeft de gebruikersnaam
door in de header. Zorg dan dat de app **alleen via die proxy** bereikbaar is
en stel `STUDENTPROGNOSE_GUI_PROXY_SECRET` in, zodat een verzoek dat om de
proxy heen gaat wordt geweigerd.

### Capaciteit en een workshop voorbereiden

Een demo-run duurt op een gewone server ongeveer een halve tot een hele minuut.
Met `MAX_RUNS` bepaal je hoeveel runs tegelijk draaien; zet het op ongeveer het
aantal kernen gedeeld door het aantal kernen per run
(`STUDENTPROGNOSE_GUI_THREADS_PER_RUN`). De server downloadt de demodata één
keer en gebruikt die daarna voor iedereen.

Voor een workshop:

1. Zonder inloggen (standaard) hoef je niemand aan te maken. Open zelf het
   adres en draai één keer de demo. Gebruik je inloggen, maak de deelnemers dan
   vooraf aan met `create-users` en test zelf één login.
2. Doe een oefenronde waarin zoveel mogelijk mensen tegelijk de demo starten.
   Zo zie je hoe lang wachten duurt.
3. Laat deelnemers in groepjes starten, of geef uitleg terwijl de eerste groep
   draait.
4. De werking van begin tot eind controleer je met
   `uv run --extra gui python scripts/test_gui_hosted.py`: twee browsers
   draaien tegelijk de demo, met een wachtrij van één run. Met
   `--auth password` test je dezelfde stappen met inloggen.

## Wanneer gebruik je wat?

| Situatie | Aanbeveling |
|----------|-------------|
| Verkennen, eenmalige run, visueel overzicht | Grafische interface |
| Workshop, of geen Python-omgeving | [Gehoste versie](#gehoste-versie-webapp) (alleen demo- of synthetische data) |
| Geautomatiseerde runs (cron, taakplanner) | CLI met `--yes` |
| Reproduceerbare scripts / CI | CLI |
| Cloud / notebooks (data in geheugen) | Python-API (`run_pipeline_from_dataframes`) |

## Feedback geven

Rechtsonder op elke pagina staat een ronde **?**-knop (*Feedback geven*). Na het typen van je feedback
opent **"Open in mail"** je eigen mailprogramma met een kant-en-klaar bericht aan
`ceda@surf.nl`; de mail verstuur je daar zelf.

## Foutmeldingen delen

De eerste keer dat je de GUI in je browser opent (in de gehoste versie: de
eerste keer in je eigen werkruimte), vraagt een balk onderin, nog vóór
je een project kiest, of je technische foutmeldingen (zonder data) met CEDA wilt
delen. Je kiest ja of nee; via *Wat wordt er gedeeld?* lees je eerst wat er wel en
niet wordt verstuurd. De balk houdt je niet tegen: zolang je niet kiest, wordt er
niets verstuurd. Na je keuze komt de vraag niet meer terug, ook niet na "nee" of in een
nieuw tabblad.

De keuze wordt overgenomen in elk project dat je in de GUI opent, aanmaakt of
draait en dat zelf nog geen keuze heeft. Een project met een eigen keuze (bijv. via
`studentprognose --foutmeldingen` in de CLI) houdt die.

Daarna zet je het aan of uit met de schakelaar **Foutmeldingen delen** linksonder in
de zijbalk. Hij staat op elke pagina, ook zonder project, en geldt voor het actieve
project en voor projecten die je daarna opent zonder eigen keuze. De **i**-knop naast
de schakelaar opent de uitleg opnieuw. Zonder toestemming verstuurt de GUI niets op de achtergrond. Zie [Foutmeldingen delen](foutmeldingen.md).

## Verhouding tot de CLI

De GUI stelt exact dezelfde opties beschikbaar als de CLI (zie
[Draaien & CLI](aan-de-slag.md)). Waar de documentatie een CLI-vlag noemt,
correspondeert die met een veld in de interface. De onderliggende pipeline,
modellen en uitvoerbestanden zijn identiek.
