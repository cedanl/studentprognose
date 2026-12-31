# Grafische interface

Naast de opdrachtregel (CLI) heeft studentprognose een optionele **grafische
interface**: een webapp waarmee je een project opzet, de configuratie
instelt en voorspellingen draait zonder de terminal te hoeven gebruiken.

De GUI is een *schil* rond de CLI. Ze bevat geen eigen modellogica: elke voorspelling
draait hetzelfde `studentprognose`-commando dat je ook zelf zou typen.

De GUI werkt alleen met het [CWF-model](methodologie/cwf.md), het aanbevolen model.
De oudere modellen (cumulatief, individueel en beide) en `tune` zitten niet meer in
de GUI. Je gebruikt ze [op de opdrachtregel](aan-de-slag.md). Heb je al uitvoer van
zo'n model, dan blijft die gewoon in je projectmap staan, maar de GUI toont hem niet.

Je draait de interface lokaal op je eigen computer, of je gebruikt een
[gehoste versie](#gehoste-versie-webapp) in de browser.

<figure class="app-preview">
  <div class="app-preview__chrome">
    <span class="app-preview__dot app-preview__dot--red"></span>
    <span class="app-preview__dot app-preview__dot--yellow"></span>
    <span class="app-preview__dot app-preview__dot--green"></span>
    <span class="app-preview__bar">localhost:8080</span>
  </div>
  <video autoplay muted loop playsinline controls preload="metadata" poster="../assets/studentprognose-walkthrough.jpg" aria-label="Walkthrough van de grafische interface: de demo openen, door het seizoen schuiven, een opleiding bekijken en een ronde Versla het model">
    <source src="../assets/studentprognose-walkthrough.webm" type="video/webm">
    <img src="../assets/studentprognose-walkthrough.gif" alt="Walkthrough van de grafische interface">
  </video>
  <figcaption>De demo openen, door het seizoen schuiven, een opleiding bekijken en raden tegen het model.</figcaption>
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

Op de startpagina staat een grafiek met verzonnen cijfers. Die laat zien hoe de marge
smaller wordt van oktober tot september. Beweeg of sleep over de grafiek, of gebruik de
pijltjestoetsen.

Met **Probeer direct met demodata** open je een project met voorbeelddata. Het
CWF-model voorspelt daarin collegejaar 2024, voor de even weken van week 2 tot en met 22.

- **Gehost** rekent de server de demo één keer uit bij het opstarten. Iedere deelnemer
  krijgt daar een eigen kopie van, dus de demo opent meteen.
- **Lokaal** duurt de demo ongeveer een minuut. Je ziet de voortgang en komt daarna
  vanzelf op *Resultaten*. Je mag intussen rondkijken: de voorspelling loopt door.

Voor de snelheid gebruikt de demo een deel van de opleidingen (Master, Niet-EER). De
demodata ligt vast op één versie en wordt na het downloaden gecontroleerd. Zo ziet
iedereen dezelfde cijfers. Lukt de download niet, dan krijg je een melding en een knop
terug naar de startpagina.

De demodata is verzonnen. Trek er geen conclusies uit over echte opleidingen of over
hoe goed het model bij jouw instelling werkt.

## Zo werkt de interface

De zijbalk toont vier stappen in volgorde, met een vinkje bij wat klaar is.

| Stap | Wat doe je er? |
|------|----------------|
| **1. Project** | Een project maken en je bestanden uploaden |
| **2. Configuratie** | Je instelling kiezen |
| **3. Uitvoeren** | Jaar en week kiezen en de voorspelling starten |
| **4. Resultaten** | De prognose bekijken, vergelijken en delen |

Daaronder staan [Benchmark](#benchmark), [Versla het model](#versla-het-model),
[Ruilspiegel en Landelijk beeld](#samen-voorbeeld-van-samenwerking) en *Zo werkt het*,
een korte uitleg van het model. Er is één project tegelijk open. Met
**Project sluiten** rechtsboven ga je naar een ander project; je bestanden blijven staan.

### Stap 1: Project

Het CWF-model heeft twee soorten bestanden nodig:

- **telbestanden**: de aanmeldingen per week, van Studielink. Vraag ze op bij het
  Studielink-aansluitpunt van je instelling;
- **het oktober-bestand**: hoeveel studenten er uiteindelijk begonnen, uit je eigen
  studentinformatiesysteem of datawarehouse.

Bij elk uploadvak staat waar je het bestand vandaan haalt en hoe het eruit moet zien. Na
het uploaden zie je per jaar welke weken er zijn en welke jaren compleet zijn. Week 39
is er niet altijd bij: dan wisselt het collegejaar.

### Stap 2: Configuratie

Meestal hoef je alleen op het tabblad **Basis** je instelling te kiezen. Wijzigingen
worden vanzelf bewaard.

!!! warning "Kies je instelling"
    Telbestanden bevatten vaak meerdere instellingen. Kies je er geen, dan telt de
    prognose **alle** instellingen bij elkaar op. *Uitvoeren* toont daarom altijd voor
    welke instelling je voorspelt. De namen komen uit de openbare DUO-lijst
    *Instellingen hbo en wo*. Wil je meerdere instellingen samen voorspellen, gebruik
    dan de CLI (`--institution`) of het tabblad **JSON**.

Op het tabblad **Geavanceerd** staan onderdelen die je zelden nodig hebt:

| Onderdeel | Waarvoor? |
|-----------|-----------|
| **CWF-model** | De belangrijkste [parameters](configuratie-referentie.md#cwf_params) van het model, zoals de zekerheid van de marge en de grenzen van de labels. De standaardwaarden zijn een goed begin. |
| **Filteren** | Alleen een deel van je opleidingen voorspellen |
| **Numerus fixus** | Opleidingen met een maximum aantal plaatsen |
| **Jaren uitsluiten** | Het model niet laten leren van een afwijkend jaar, zoals de coronajaren |
| **Controle van je telbestanden** | Scheidingsteken, kolommen en herkomstcodes, als jouw bestanden afwijken van Studielink |
| **Verwerking** | Dubbele of verwijderde rijen, en hoeveel rekenkracht een run gebruikt |

Opleidingen zoek je op naam of isatcode. Waar de namen vandaan komen lees je bij
[Opleidingsnamen](je-data-voorbereiden.md#opleidingsnamen).

Het tabblad **JSON** toont het hele configuratiebestand, ook de onderdelen die niet op de
andere tabbladen staan. Een fout in de JSON zie je meteen; de GUI bewaart alleen een
geldige configuratie. Werk niet tegelijk in twee tabbladen: wat je het laatst opslaat, geldt.

### Stap 3: Uitvoeren

Kies het **collegejaar** en de **week van de aanmeldingen**. Laat je de week leeg, dan
gebruikt de GUI de huidige week. Je kunt meer weken invullen (`6 14 22`) of een reeks
(`1:20`). Dan kun je op *Resultaten* het seizoen afspelen.

**Van welke jaren leert het model?** laat zien welke jaren meedoen. Dat zijn de jaren
waarvoor je zowel telbestanden als oktobercijfers hebt, vanaf het ingestelde eerste jaar
en zonder de uitgesloten jaren. Een later jaar dan het voorspelde jaar telt nooit mee.

Tijdens de run volg je de voortgang per week. Je mag naar een andere pagina gaan: de run
loopt door en onderin elke pagina zie je hoe ver hij is. De technische log staat ingeklapt
en opent vanzelf als er iets misgaat. Mislukt een run of stop je hem, dan blijven je
vorige resultaten staan.

De GUI kan tijdens een run geen vragen beantwoorden en draait daarom met `--yes`. Vindt
de [controle](validatie.md) een probleem waarvoor de opdrachtregel zou stoppen, dan gaat
de run door en staat dat na afloop in een duidelijke waarschuwing. Neem die serieus.

Onder **Meer opties** kun je het inlezen overslaan, bekende waarschuwingen verbergen en
het commando voor de opdrachtregel kopiëren.

## Resultaten bekijken

De eerste keer kun je een korte **rondleiding** volgen. De pagina opent met het laatste
jaar en de laatste week.

**Jaar en week.** Met de weekschuif loop je door de weken; met de afspeelknop zie je het
hele seizoen voorbijkomen. Alles op de pagina gaat over de gekozen week. Voorspellingen
uit verschillende weken gaan over dezelfde studenten en mag je dus niet optellen.

**Totale voorspelling.** Het grote getal telt alle prognoses op. Is de werkelijke instroom
van al die opleidingen bekend, dan staat die eronder. De as van de grafiek begint niet bij
0, zodat verschillen tussen weken zichtbaar zijn: lees dus de getallen, niet alleen de lijn.

Bij het totaal staat bewust geen marge. De marges gelden per opleiding en herkomst en
kun je niet optellen. Je ziet daarom de marge bij een **doorsnee opleiding**: bij 41% is
de marge van een opleiding met 100 verwachte studenten ongeveer 41 studenten breed.

**Is het model beter dan vorig jaar aanhouden?** Deze kaart vergelijkt het model met de
eenvoudigste voorspelling die je kunt doen: evenveel studenten als vorig jaar. *14%
ernaast* betekent: alle afwijkingen opgeteld, te hoog en te laag, zijn 14% van de
werkelijke instroom. Grote opleidingen tellen dus zwaarder. Alleen opleidingen waarvan de
prognose, de werkelijke instroom én de instroom van vorig jaar bekend zijn doen mee. Is
vorig jaar aanhouden beter, dan staat dat er ook. Voor een jaar dat nog loopt is er geen
vergelijking; gebruik dan de [benchmark](#benchmark).

**Per opleiding.** De grafiek toont de grootste twaalf opleidingen uit je selectie: de
prognose (blauwe stip), de marge (balk in de kleur van het label) en de werkelijke
instroom (donkere ruit). Ligt de ruit buiten de balk, dan viel de uitkomst buiten de
marge. Zoeken en filteren geldt voor deze grafiek en de tabel, niet voor het totaal.

!!! tip "Het label en de fout zeggen iets anders"
    Het label (Groen, Oranje of Rood) zegt **vooraf** hoe zeker de prognose is. De fout
    zegt **achteraf** hoe goed hij was. Een groene prognose kan er dus toch naast zitten.
    De regels staan bij [Betrouwbaarheidslabel](methodologie/cwf.md#betrouwbaarheidslabel).

### Eén opleiding bekijken

Klik op een opleiding voor een venster met:

- de prognose, de marge, de werkelijke instroom en het verloop per week;
- waarom de opleiding dit label heeft. De uitvoer bevat wel hoeveel aanmeldingen er
  meestal binnen zijn, maar niet de fouten uit eerdere jaren. Ligt het niet aan het
  eerste, dan noemt de uitleg de redenen die overblijven;
- **Wat als er meer of minder aanmeldingen zijn?** Met de schuif zie je hoe de prognose
  verandert;
- het **aanmeldverloop** met hooguit drie eerdere jaren. Dat komt uit de huidige
  bestanden van je project. Heb je die na de run vervangen, dan kan het afwijken;
- **Maak hier één A4 van**: een overzicht van deze opleiding om te printen of als pdf te
  bewaren, bijvoorbeeld voor een gesprek met de opleiding.

!!! warning "Wat de wat-als-schuif niet doet"
    De schuif rekent met de formule van het model: alleen het deel van de prognose dat op
    de aanmeldingen van nu leunt, verandert mee. Vroeg in het seizoen is dat deel klein en
    verandert de prognose dus nauwelijks. De marge en het label rekent de schuif niet
    opnieuw uit, en een maximum door een numerus fixus telt niet mee. Het is een
    gevoeligheidstest, geen nieuwe voorspelling.

### Delen en presenteren

- **Dashboards om te delen** opent twee zelfstandige pagina's: *Per opleiding* en
  *Eindoverzicht*. Zie [Output begrijpen](output-begrijpen.md#interactief-dashboard).
- **Download uitkomsten** geeft een zip met de Excel-bestanden en de dashboards.
- **Presenteren** rechtsboven maakt alles groter en verbergt het menu, handig op een
  beamer. Met de knoppen onderin ga je naar een andere pagina; met Esc stop je.

## Benchmark

Hoe goed was het model in eerdere jaren? Op deze pagina doe je alsof het toen is: het
model voorspelt afgeronde jaren opnieuw, met alleen de kennis van dat moment. Daarna zie
je per jaar hoe ver het model ernaast zat, hoe ver *evenveel als vorig jaar* ernaast zat,
en hoe vaak de werkelijke instroom binnen de marge viel.

De week staat op 14, begin april. Probeer ook een vroege en een late week. Hoe de meting
werkt lees je bij [Benchmarks](methodologie/benchmarks.md#cwf-model).

## Versla het model

Een spel voor een workshop of een teamoverleg. Je krijgt vijf opleidingen uit een vroege
week, met de aanmeldingen tot nu toe en de instroom van vorig jaar. Je schat hoeveel
studenten er beginnen en ziet daarna wie er dichterbij zat: jij of het model.

Het spel laat goed zien hoe moeilijk voorspellen is. Het bewijst niet hoe goed het model
is: vijf opleidingen zijn daarvoor te weinig. Gebruik daarvoor de benchmark. Het spel
heeft een jaar nodig waarvan de werkelijke instroom bekend is, en slaat opleidingen met
minder dan 15 studenten over.

## Samen: voorbeeld van samenwerking

De pagina's **Ruilspiegel** en **Landelijk beeld** laten zien wat instellingen aan elkaar
kunnen hebben. Je hebt er geen project voor nodig. Ze zijn bedoeld voor een workshop: bij
elke opleiding en sector staat een vraag om samen te bespreken.

!!! warning "Alle cijfers zijn verzonnen"
    Deze pagina's gebruiken fictieve cijfers en fictieve instellingen. Er wordt
    niets verstuurd en je eigen project wordt niet gelezen. Trek er dus geen
    conclusies uit; ze zijn bedoeld om het gesprek over samenwerken te starten.

Het principe is **geef om te krijgen**: je ziet eerst precies welke cijfers je zou
delen, en pas daarna gaat de vergelijking open. Met **Trek mijn cijfers terug** sluit
je hem weer.

- **Ruilspiegel** vergelijkt je prognose per opleiding met die van vergelijkbare
  opleidingen. Je ziet of je afwijkt, en of het verschil al in de aanmeldingen zit
  of pas daarna ontstaat.
- **Landelijk beeld** vergelijkt je instroom per sector met die van alle
  deelnemers samen: speelt een daling overal, of vooral bij jou? *Landelijk*
  betekent hier alle deelnemende instellingen, niet heel Nederland.

### Vergelijken met één hogeschool

Het groepscijfer laat zien dát je afwijkt. Om te begrijpen waaróm, kun je bij een
opleiding in de Ruilspiegel kiezen voor **Vergelijk met een hogeschool**. In dit
voorbeeld speel je beide kanten:

1. **Kiezen.** Je kiest een hogeschool die gevonden wil worden, schrijft een korte vraag
   en kiest wat jullie delen.
2. **Antwoord.** Je wisselt naar de andere hogeschool en beslist: *Akkoord*, minder
   delen, of *Nu niet*.
3. **Samen inzien.** Na akkoord zien jullie allebei precies hetzelfde.
4. **Gesprek.** Je kiest een moment en krijgt drie vragen mee.

Drie regels gelden altijd. Niemand ziet cijfers vóór een akkoord. Wat de een niet deelt,
ziet de ander ook niet. En stoppen of weigeren kan zonder uitleg. Wat iemand al heeft
gezien, kun je niet terugnemen. In het echt horen daar dus vooraf afspraken bij, ook over
mededinging en vertrouwelijkheid.

### Waarom deze grenzen?

Twee keuzes houden de vergelijking eerlijk. Een groepscijfer verschijnt pas vanaf
**vijf andere instellingen**, zodat niemand te herleiden is. En een verschil tot en
met **vier procentpunt** heet *in lijn*, omdat zo'n verschil bij een kleine opleiding
al door een paar studenten ontstaat.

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
je **In de wachtrij, plek N**. Je run start vanzelf zodra er plek is. Je mag
intussen naar een andere pagina van de app. Sluit je de app helemaal, dan verlaat
je run na ongeveer een minuut de rij; een run die al draait, loopt door. Met
**Stop** verlaat je de rij ook. Je kunt één run tegelijk hebben.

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
| `STUDENTPROGNOSE_GUI_FEEDBACK_URL` | formulier van CEDA | Eigen [feedbackformulier](#een-eigen-formulier-gebruiken), of `off` om feedback uit te zetten. |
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

De demo rekent de server één keer uit bij het opstarten, en opnieuw na een nieuwe versie.
Daarna opent hij voor iedereen meteen. De ruwe databestanden staan
er maar één keer; een kopie kost daardoor ongeveer 70 MB. Reken bij dertig deelnemers die
de demo één keer openen op ruim 2 GB, plus wat ze zelf uploaden. Wie de demo opnieuw
begint, krijgt een nieuwe kopie; de oude verdwijnt na de bewaartermijn.

Een eigen voorspelling duurt op een gewone server een halve tot een hele minuut.
Met `MAX_RUNS` bepaal je hoeveel runs tegelijk draaien; zet het op ongeveer het
aantal kernen gedeeld door het aantal kernen per run
(`STUDENTPROGNOSE_GUI_THREADS_PER_RUN`). De server downloadt de demodata één
keer en gebruikt die daarna voor iedereen.

Voor een workshop:

1. Start de server ruim van tevoren, zodat de demo klaarstaat. Op de startpagina staat
   dan dat hij meteen opent. Zonder inloggen (standaard) hoef je niemand aan te maken. Gebruik je inloggen, maak de deelnemers dan
   vooraf aan met `create-users` en test zelf één login.
2. Doe een oefenronde waarin zoveel mogelijk mensen tegelijk een **eigen** voorspelling
   starten. Zo zie je hoe lang wachten duurt.
3. Laat deelnemers in groepjes voorspellen, of laat ze tijdens het wachten *Versla het
   model* spelen met de demo.
4. De werking van begin tot eind controleer je met
   `uv run --extra gui python scripts/test_gui_hosted.py`: twee browsers
   draaien tegelijk de demo, met een wachtrij van één run, en een derde opent de
   kant-en-klare demo. Met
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

Rechtsonder op elke pagina staat een ronde knop voor feedback. Die opent de pagina
**Feedback** in een nieuw tabblad, zodat blijft staan waar je mee bezig was. De pagina
staat ook in de zijbalk, lokaal en in de gehoste versie. Je vult er een kort formulier van
CEDA in. Alle vragen zijn optioneel.

Zie je een leeg vlak in plaats van het formulier? Dan houdt je browser of het netwerk van
je instelling het tegen. Kies **Openen in nieuw tabblad**.

Het formulier staat bij Microsoft Forms. Je browser maakt daar pas verbinding mee als je de
pagina Feedback opent. De tool bewaart je antwoorden niet en stuurt niets mee over je
project. Alleen de beheerders van het formulier zien wat je invult. Zet er geen namen of
studentgegevens in.

### Een eigen formulier gebruiken

Met `STUDENTPROGNOSE_GUI_FEEDBACK_URL` kies je een ander formulier of zet je de pagina uit.
Dat werkt lokaal en gehost.

| Waarde | Wat gebeurt er? |
|--------|-----------------|
| Leeg | De pagina toont het formulier van CEDA. |
| Een `https`-link | De pagina toont jouw formulier. |
| `off` | De knop en de pagina verdwijnen. |

Gebruik de link voor invullers, niet de link waarmee je het formulier bewerkt. Bij een
ongeldige link start de app niet en meldt hij wat er mis is. Test ook of het formulier
zonder inloggen opent. Bij Google Forms gebruik je de lange link
(`docs.google.com/forms/…/viewform`), omdat de korte link niet altijd in een pagina past.

!!! note "Feedback uit eerdere versies"
    Eerdere versies bewaarden feedback in `feedback.jsonl` in de datamap. Dat bestand blijft
    staan, maar er komt niets meer bij.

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

De GUI draait dezelfde pipeline als de CLI, met `-d cwf`, `-sy f` (eerstejaars),
`--dashboard` en `--yes`. Andere modellen, hogerejaars en volume gebruik je
[op de opdrachtregel](aan-de-slag.md).

## Herkomst van lettertypen en beeld

De GUI laadt niets van andere websites. Meegeleverd zijn het lettertype Plus Jakarta Sans
en de iconen van Font Awesome Free (beide SIL Open Font License 1.1), en illustraties en
het logo van Npuls (CC BY-SA 4.0). De licenties staan in `gui/assets/`.
