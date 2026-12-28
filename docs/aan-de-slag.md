# Draaien & CLI

Deze pagina legt uit wat de CLI-vlaggen doen en hoe je gerichte runs draait. Wil je eerst gewoon íéts zien draaien? Doe de [Snelstart](snelstart.md) met demodata.

!!! abstract "In het kort"
    - `studentprognose` (zonder vlaggen) draait het **CWF-model** op de laatste beschikbare week/jaar: per opleiding een prognose met 95%-interval en betrouwbaarheidslabel.
    - `-w` = **peilweek**, `-y` = **collegejaar**, `-d` = welk **model**: `cwf` (standaard), of een van de [andere modellen](#andere-modellen-d-c-d-i-d-b) (`c`, `i`, `b`).
    - Output staat in `data/output/`, bij een standaardrun in `output_first-years_cwf.xlsx`. Zie [Output lezen](output-begrijpen.md).

## Projectmap aanmaken

Draai eenmalig in je werkmap:

```bash
studentprognose init
```

Dit schrijft de configuratie en mapstructuur:

- `configuration/configuration.json` — configuratie met alle standaardwaarden
- `configuration/filtering/base.json` — leeg filter (geen opleiding-/herkomstfilter)
- `data/input_raw/telbestanden/` — map voor je Studielink-telbestanden
- `data/input_raw/README.md` — beschrijving van welke bestanden hier horen
- `data/output/` — map voor de output én de doorlopende audittrail (`_totaal_*.xlsx`)

Daarna vraagt `init` of je **demodata wilt downloaden** (8 MB: telbestanden, oktobertelling én individuele aanmelddata — genoeg voor alle modellen) zodat je direct kunt draaien zonder eigen data. Kies `n` als je meteen je eigen data wilt gebruiken.

Bestaat een bestand al, dan wordt het overgeslagen; je kunt `init` veilig opnieuw draaien. Eigen data klaarzetten doe je op [Je data klaarzetten](je-data-voorbereiden.md).

## Wat voorspelt `-w 16 -y 2024`?

`-w` is de **peilweek** (kalenderweek 1–52) en `-y` het **collegejaar** waarvoor je een prognose wilt. `-w 16 -y 2024` betekent: *"gebruik alle vooraanmelddata tot en met week 16 van collegejaar 2024 en geef me het verwachte aantal inschrijvingen voor datzelfde jaar"*.

Het CWF-model doet dat in één stap, zonder de aanmeldcurve eerst door te trekken naar het eind van het seizoen:

1. **De pijplijn** in week 16: gewogen vooraanmelders plus inschrijvingen.
2. **Het ratiosignaal**: pijplijn × de verhouding *instroom / pijplijn* die de opleiding in week 16 van eerdere jaren had.
3. **De prior**: wat je zonder aanmeldingen zou verwachten, meestal de instroom van vorig jaar.
4. **De vulgraad** bepaalt de mix: welk deel van hun aanmeldpiek eerdere jaren in week 16 al hadden bereikt. Vroeg in de cyclus weegt de prior zwaar, laat in de cyclus het ratiosignaal.
5. Daaromheen een **95%-predictie-interval** en een **label** (Groen/Oranje/Rood), op basis van hoe sterk de instroom jaarlijks schommelt en hoe ver het model er in eerdere jaren in deze week naast zat.

!!! example "Rekenvoorbeeld · B Psychologie · NL (synthetische data)"
    **178** in de pijplijn @ wk 16 &nbsp;→&nbsp; ratiosignaal 178 × 2,30 = **409** · prior **390** · vulgraad **0,36** &nbsp;→&nbsp; prognose **397** (interval 341–456, **Oranje**)

    <iframe src="../assets/plots/whatif_cwf.html" width="100%" height="520" frameborder="0" style="border-radius: 8px;"></iframe>

    De blauwe lijn is de pijplijn van dit jaar tot het peilmoment; de grijze lijnen zijn eerdere jaren. Omdat die in week 16 pas op ~36% van hun piek stonden, leunt de prognose nog voor bijna twee derde op de prior. Het label is Oranje: bruikbaar als indicatie, plan met het interval. Zie [CWF-model](methodologie/cwf.md) voor de formules.

??? note "Zo doet het cumulatieve spoor (`-d c`) het"
    Het cumulatieve spoor werkt in twee stappen: eerst trekt SARIMA de aanmeldcurve door naar week 38, daarna vertaalt een XGBoost-regressor de verwachte vooraanmelders naar inschrijvingen. Het geeft een puntprognose zonder interval.

    **178** vooraanmelders @ wk 16 &nbsp;→&nbsp; **520** verwacht @ wk 38 &nbsp;→&nbsp; **400** ingeschreven (77% yield)

    <iframe src="../assets/plots/whatif_timeline.html" width="100%" height="540" frameborder="0" style="border-radius: 8px;"></iframe>

    De blauwe lijn toont de geobserveerde cumulatieve vooraanmelders tot peilmoment (wk 16); de oranje lijn is de SARIMA-extrapolatie naar week 38. De band groeit met de horizon: ±12 bij peilmoment, ±34 bij wk 38.

!!! info "Waarom elke week opnieuw draaien?"
    Eén peilweek geeft het beeld van *dat* moment. Draai je wekelijks, dan volg je de trends mee — het knikpunt rond de 1-mei-deadline, een achterblijvende zomernaloop — en zie je vroege signalen om capaciteit en marketing tijdig bij te sturen.

## Eerste run

Laat je `-w` en `-y` weg, dan kiest de pipeline automatisch de **laatste beschikbare week en jaar uit je inputdata**. Dat voorkomt dat de tool faalt omdat de huidige systeemweek nog niet in je trainingsdata zit.

```bash
studentprognose                    # CWF-model, laatste week/jaar (standaard)
studentprognose -w 10 -y 2024      # specifieke week en jaar
studentprognose -w 10 -y 2024 --dashboard   # met interactief dashboard
studentprognose --noetl            # data al eerder verwerkt — sla ETL over
```

Het CWF-model heeft de **telbestanden** en de **oktobertelling** nodig. Ontbreekt de oktobertelling, dan stopt de run direct met een melding (zie [Andere modellen](#andere-modellen-d-c-d-i-d-b) voor het alternatief).

!!! warning "Overgestapt van v1.8 of eerder?"
    Tot en met v1.8 draaide `studentprognose` zonder `-d` beide sporen (`-d b`). Nu is dat het CWF-model, en de run meldt dat op de eerste regel (`Model: CWF (standaard, -d cwf)`). Draai je de tool vanuit een taakplanner of script zonder `-d` en wil je het oude gedrag houden, voeg dan `-d b` toe. Gebruik je `-sk` (backtesting) zonder `-d`, dan moet je nu `-d c` of `-d b` toevoegen: het CWF-model ondersteunt `-sk` niet.

## CLI-referentie

Alle opties: `studentprognose --help`.

### Subcommando's

| Commando | Beschrijving |
|----------|-------------|
| `init` | Maak een nieuwe projectmap aan met configuratie en mappenstructuur |
| `benchmark` | Vergelijk alternatieve modellen (`-d c`, `-d i` of `-d cwf` verplicht, zie [Benchmarks](methodologie/benchmarks.md)) |
| `tune` | Stem het cumulatieve spoor af (`-d c` verplicht, zie [Hyperparameter tuning](gevorderd-gebruik.md#hyperparameter-tuning)) |

### Vlaggen

| Vlag | Waarden | Standaard | Beschrijving |
|------|---------|-----------|-------------|
| `-w` | weeknummer(s) | laatste week in data | Voorspelweek(en), bijv. `-w 10` of `-w 8:12` |
| `-y` | jaar(en) | laatste jaar in data | Voorspeljaar(en), bijv. `-y 2024` of `-y 2023 2024` |
| `-d` | `cwf` / `c` / `i` / `b` | `cwf` | Model: `cwf` (zie [hieronder](#-d-cwf-het-cwf-model-standaard)), of een van de [andere modellen](#andere-modellen-d-c-d-i-d-b): `cumulative`, `individual`, `both` |
| `-sy` | `f` / `h` / `v` | `f` | Studentjaar: `first-years`, `higher-years`, `volume` |
| `-c` | pad | `configuration/configuration.json` | Configuratiebestand |
| `-f` | pad | `configuration/filtering/base.json` | Filterbestand |
| `--institution` | instellingscode(s) | alle instellingen | Beperk de teldata tot één of meer instellingen — zie [hieronder](#-institution) |
| `-sk` | getal | `0` | Skip N jaren (backtesting); alleen met `-d c`, `-d i` of `-d b` |
| `--noetl` | — | uit | Sla ETL én validatie over |
| `--yes` | — | uit | Sla validatieprompts over (voor CI/CD) |
| `--no-warnings` | — | uit | Onderdruk UserWarning-meldingen (historisch realisme, ontbrekende lag-fallback). Een met `--yes` overgeslagen hard stop (`[--yes]`) blijft altijd zichtbaar |
| `--dashboard` | — | uit | Genereer interactieve dashboards (`data/output/visualisations/`) |
| `--foutmeldingen` | `aan` / `uit` / `status` | nog niet gekozen (= uit) | Foutmeldingen delen met CEDA voor dit project: keuze opslaan of tonen, daarna stopt de tool. Zie [Foutmeldingen delen](foutmeldingen.md) |
| `--tune-target` | `regressor` / `sarima` / `both` | `regressor` | Welke trap `tune` afstemt |
| `--ci test N` | getal | — | Testmodus: beperkt tot N opleidingen |

Weekbereiken mogen: `-w 8:12` = `-w 8 9 10 11 12`.

!!! info "Eenmalige vraag over foutmeldingen"
    Bij `studentprognose init` of de eerste run in een project vraagt de tool of je technische foutmeldingen (zonder data) met CEDA wilt delen. Een leeg antwoord is nee. Met `--yes` of zonder terminal (scripts, taakplanner) wordt niets gevraagd en niets verstuurd. Zie [Foutmeldingen delen](foutmeldingen.md).

!!! note "Eerstejaars als focus"
    De tool draait standaard op `-sy f` (eerstejaars). Volume (`-sy v`) is een vervolgstap — gebruik die pas als je eerstejaarsvoorspelling op orde is.

!!! info "Hogerejaars (`-sy h`) heeft eerdere prognoses nodig"
    Een hogerejaarsvoorspelling bouwt voort op eerdere prognoses met realisaties, uit het bestand in `paths.path_latest_<modus>` (standaard `data/input/totaal_<modus>.xlsx`). Een gewone run maakt dat bestand **niet** aan; je maakt het met `scripts/append_studentcount_and_compute_errors.py`. Ontbreekt het, dan stopt de run met exitcode 1. Met `-d both` is hogerejaars niet mogelijk.

### `--institution`

De landelijke Studielink-teldata bevat rijen van álle instellingen. Met `--institution` scoop je de run op je eigen instelling(en):

```bash
studentprognose --institution 21PC          # één instelling
studentprognose --institution 21PC 00IC      # meerdere
```

De vlag overschrijft de config-key [`institution_filter`](configuratie.md#institution_filter-beperk-de-teldata-tot-een-of-meer-instellingen); laat je hem weg, dan geldt de configuratiewaarde. Een onbekende code stopt de run met een duidelijke fout. Zet je je eigen Brincode vast in de config, dan hoef je de vlag niet elke keer mee te geven.

!!! warning "Standaard reken je over álle instellingen"
    Zonder filter rekent het model over de héle landelijke teldata — zelden wat je wilt. De run print bij elke start één regel met de scope, zodat je nooit ongemerkt over de verkeerde (of alle) instellingen rekent. Zet daarom je eigen Brincode vast via [`institution_filter`](configuratie.md#institution_filter-beperk-de-teldata-tot-een-of-meer-instellingen).

### `-d cwf`: het CWF-model (standaard)

Zonder `-d` (of met `-d cwf`) draait het [CWF-model](methodologie/cwf.md) (confidence-weighted forecast). Het voorspelt de eindinstroom rechtstreeks uit de telbestanden en geeft per prognose een 95%-predictie-interval en een betrouwbaarheidslabel (Groen/Oranje/Rood).

```bash
studentprognose -w 16 -y 2025 --dashboard
studentprognose benchmark -d cwf -w 16           # backtest per afgerond collegejaar
```

- Nodig: telbestanden én het oktoberbestand (de werkelijke instroom van eerdere jaren). Individuele aanmelddata is niet nodig.
- Output: `data/output/output_first-years_cwf.xlsx` met de kolommen `Prognose_cwf`, `cwf_ondergrens`, `cwf_bovengrens`, `cwf_betrouwbaarheid`, `cwf_vulgraad`, `cwf_ratiofactor` en `cwf_gewicht`. Zie [Output lezen](output-begrijpen.md#prognose-van-het-cwf-model-standaard).
- Het eerste jaar in je data krijgt geen prognose: het model leert van eerdere jaren. De demodata begint in 2020, dus daar voorspel je vanaf 2021. In de eerste jaren zijn alle labels Rood: voor Oranje of Groen zijn minstens drie eerdere jaren nodig.
- Niet ondersteund: `-sk` (het model backtest zichzelf al zonder look-ahead; gebruik `benchmark -d cwf`) en `tune`.

### Andere modellen (`-d c`, `-d i`, `-d b`)

Het oorspronkelijke ensemble blijft beschikbaar. Je kiest het expliciet met `-d`:

```bash
studentprognose -d c -w 16 -y 2024      # cumulatief spoor: SARIMA + XGBoost + ratio-model
studentprognose -d i -w 16 -y 2024      # individueel spoor: inschrijfkans per aanmelder
studentprognose -d b -w 16 -y 2024      # beide sporen, gecombineerd in het ensemble
```

Wanneer gebruik je die nog?

- **Je hebt geen oktobertelling.** Het CWF-model en het cumulatieve spoor leren allebei van de werkelijke instroom van eerdere jaren; zonder oktobertelling draaien ze wel, maar voorspellen ze niets. Het **individuele spoor** (`-d i`) leert van de inschrijfstatus per aanmelder en werkt dan wél, mits je individuele aanmelddata hebt.
- **Je wilt vergelijken met eerdere prognoses** die met het ensemble zijn gemaakt, of met `-sk` backtesten.
- **Je wilt hyperparameters afstemmen** met `tune` (alleen `-d c`).

Hoe de sporen werken staat bij [Methodologie → Cumulatief & individueel](methodologie/index.md#cumulatief-individueel-en-ensemble).

## De tool vanuit Python of de cloud aansturen

Wil je `studentprognose` aanroepen vanuit een notebook, MS Fabric, Databricks of cloud-opslag, hyperparameters afstemmen, of het model evalueren met scalaire metrieken? Zie [Gevorderd gebruik](gevorderd-gebruik.md). Voor een gewone prognose via de command line heb je dat niet nodig.

!!! tip "Kant-en-klare notebooks voor het dataplatform van je instelling"
    Voor instellingen is er een aparte, **privé** repository met kant-en-klare notebooks, SQL en uitleg per dataplatform (zoals Microsoft Fabric en Databricks), die instellingen met elkaar delen: [cedanl/studentprognose-platforms](https://github.com/cedanl/studentprognose-platforms). Toegang vraag je aan via [ceda@surf.nl](mailto:ceda@surf.nl). Zonder toegang geeft de link een 404-pagina.

## Bekende valkuil: stille modus-downgrade

!!! warning "Let op bij `-d b`"
    Gebruik je `-d both` maar ontbreekt de individuele aanmelddata (of mist die de verwachte jaren), dan **valt de pipeline terug op `-d cumulative`**. Je krijgt een waarschuwing, maar de output bevat dan alleen cumulatieve voorspellingen — geen ensemble, geen `SARIMA_individual`.

    Verwacht je het ensemble? Controleer of de `SARIMA_individual`-kolommen in je output staan.

## Veelvoorkomende fouten

!!! tip "Een mislukte run kost je geen eerdere resultaten"
    Mislukt een run of breek je hem af, dan blijven de outputbestanden van je vorige geslaagde run staan. Nieuwe bestanden worden pas aan het eind van een run, in één stap, over de oude heen gezet.

Installatiefouten (`command not found`, `ModuleNotFoundError`) staan bij [Installeren → Installatie mislukt?](installeren.md#installatie-mislukt).

??? failure "`TerminatedWorkerError` tijdens SARIMA (Windows)"
    Een worker-proces is op signaal-niveau gestopt — meestal geheugendruk bij veel parallelle workers op een laptop met beperkt RAM. De pipeline probeert automatisch opnieuw met 2 workers. Werkt dat niet, zet dan in `configuration/configuration.json`:

    ```json
    "runtime": { "cpu_count": 1 }
    ```

    `cpu_count: 1` schakelt parallelisatie uit. Trager, maar zonder worker-spawns en daarmee zonder deze klasse fouten.
