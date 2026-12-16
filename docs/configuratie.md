# Configuratie

!!! tip "Snelste route"
    De meeste gebruikers hoeven alleen hun eigen instelling (`institution_filter`) en eventueel een `numerus_fixus` in te stellen. Voor het CWF-model (de standaard) loop je daarnaast [`cwf_params`](#model_configcwf_params-het-cwf-model) na als je een uitzonderlijk jaar in je historie hebt of een nieuwe opleiding start. Alle andere secties kunnen op hun standaardwaarde blijven staan.

De pipeline wordt geconfigureerd via `configuration/configuration.json`.

## Beginnen

Voer eenmalig `studentprognose init` uit in je werkmap. Dit schrijft een startconfiguratie met alle standaardwaarden. Je hoeft daarna alleen de velden aan te passen die bij jouw instelling afwijken.

## Voorbeeld minimale configuratie

In de praktijk pas je meestal maar 2-3 velden aan. Alle andere secties op deze pagina zijn referentie die je gerust kunt overslaan tot je ze nodig hebt.

Omdat de pipeline standaardwaarden inbouwt, hoef je alleen te specificeren wat afwijkt. Een typische startconfiguratie bevat alleen de instelling-specifieke velden:

```json
{
    "institution_filter": ["21PC"],
    "numerus_fixus": {
        "56551": 340
    },
    "model_config": {
        "cwf_params": {
            "year_weight_overrides": { "2021": 0.5 }
        }
    }
}
```

Dit scoopt de teldata op één instelling, geeft één numerus-fixusopleiding een capaciteit (op Isatcode) en laat het CWF-model collegejaar 2021 half zo zwaar wegen. Alle overige velden — paden, kolomnamen, modelparameters, ensemble-gewichten — vallen terug op de ingebakken standaardwaarden. Voer `studentprognose init` uit om een volledig ingevuld startbestand te krijgen dat je als referentie kunt gebruiken.

## Hoe configuratie laden werkt

De pipeline laadt altijd eerst de **ingebakken standaardwaarden** uit het package, en past jouw `configuration.json` daar bovenop als een *overschrijving*. Dat betekent:

- Je hoeft alleen te specificeren wat afwijkt van de standaard.
- Een ontbrekend veld in jouw bestand valt automatisch terug op de standaardwaarde.
- Als het configuratiebestand helemaal niet bestaat, worden de standaardwaarden gebruikt en verschijnt er een waarschuwing.

Het bestand heeft de onderstaande secties. De kolom **Pas je aan?** geeft aan hoe vaak je een sectie in de praktijk zelf wijzigt — de meeste kun je op de standaard laten staan.

| Sectie | Pas je aan? | Wat het doet |
|--------|-------------|--------------|
| `institution_filter` | Ja | Beperkt de teldata tot je eigen instelling(en). |
| `numerus_fixus` | Ja | Legt de capaciteit vast van opleidingen met een numerus fixus. |
| `ensemble_override_cumulative` | Ja | Radboud-specifieke lijst; vervangen of leegmaken voor je eigen instelling. |
| `exclude_from_combined` | Ja | Radboud-specifieke lijst; vervangen of leegmaken voor je eigen instelling. |
| `paths` | Zelden | Bestandspaden voor input- en outputbestanden. |
| `telbestand_filename_patterns` | Zelden | Herkent telbestanden aan hun bestandsnaam; alleen nodig bij afwijkende naamgeving. |
| `cumulative_input` | Zelden | Zet ruwe telbestanden om; staat standaard op het Studielink SQL-formaat. |
| `validation` | Zelden | Overschrijft validatiedrempels; alleen wat afwijkt van de standaard. |
| `runtime` | Zelden | Uitvoerparameters zoals het aantal CPU-cores. Op een gedeelde server begrens je dat ook met de omgevingsvariabele `STUDENTPROGNOSE_MAX_CPU` (zie [referentie](configuratie-referentie.md#cpu_count)). |
| `model_config` | Zelden | Modelparameters (statusmapping, trainingsjaren, modelkeuze) en de parameters van het CWF-model (`cwf_params`, zie [hieronder](#model_configcwf_params-het-cwf-model)). |
| `excluded_data_points` | Zelden | Sluit bekende probleemjaren uit de trainingsdata; standaard leeg. |
| `ensemble_weights` | Zelden | Weegt het individuele en cumulatieve model in het ensemble. |
| `model_features` | Zelden | Bepaalt welke kolommen als features in de modellen gaan. |
| `columns` | Zelden | Vertaalt eigen kolomnamen naar de namen die de pipeline verwacht. |
| `error_reporting` | Via vraag of schakelaar | Of je technische foutmeldingen (zonder data) met CEDA deelt; standaard uit (zie [hieronder](#error_reporting-foutmeldingen-delen)). |
| `column_roles` | Nee | Interne koppeling van rollen aan kolomnamen; vrijwel nooit aanpassen. |

## `numerus_fixus`

Een object met **programmasleutels** als keys en het maximale inschrijvingsaantal (de NF-capaciteit) als waarde. Numerus-fixus-opleidingen krijgen een aparte behandeling. Het CWF-model kapt de som van de prognoses en bovengrenzen af op de capaciteit en laat numerus-fixusbachelors niet lenen van andere opleidingen (zie [CWF-model](methodologie/cwf.md#vergelijkbare-opleidingen-de-pool)). Het cumulatieve spoor gebruikt een eigen regressor (los van de gedeelde pool), een capaciteitsplafond en aparte foutrapportage.

```json
{
    "numerus_fixus": {
        "56604": 350,
        "50033": 260
    }
}
```

Als in het cumulatieve spoor de gesommeerde voorspelling het maximum overschrijdt, wordt het overschot afgetrokken van de NL-herkomstgroep — zie [Ratio-model](methodologie/ratio-model.md) voor de achtergrond van die keuze. Opleidingen die hier niet staan worden niet gecapped.

!!! danger "De sleutel moet exact matchen met de programmakolom (`Croho groepeernaam`)"
    De NF-behandeling grijpt **alleen** aan als de sleutel exact overeenkomt met een waarde in de programmakolom van je data. Welk formaat dat is, hangt af van je instelling:

    - **CWF-model en cumulatief spoor** — de programmakolom bevat sinds de Isatcode-migratie de numerieke **Isatcode** (CROHO-code, bijv. `56604`). Gebruik dan de Isatcode als sleutel.
    - **Individueel spoor / legacy** — de programmakolom bevat de **leesbare opleidingsnaam** (bijv. `"B Geneeskunde"`). Gebruik dan de naam als sleutel.

    Het dtype maakt niet uit: een numerieke sleutel wordt automatisch als getal geïnterpreteerd (`"56604"` en `56604` zijn equivalent). Dat geldt zowel voor de CLI als voor de Python-API (`run_pipeline_from_dataframes`, bijvoorbeeld in een notebook). JSON kent geen inline-commentaar, dus noteer de leesbare naam bij voorkeur in je eigen documentatie of changelog naast de Isatcode.

!!! tip "In de grafische interface kies je de sleutel uit een keuzelijst"
    Werk je via de [grafische interface](gui.md), dan biedt de tab **Geavanceerd** zowel bij *Numerus fixus → Programmasleutel* als bij *Filteren → Opleidingen* een zoekbare keuzelijst met de Isatcodes uit je data (met de opleidingsnaam erachter waar bekend). Je kunt op Isatcode of naam zoeken; de opgeslagen waarde is altijd de Isatcode. Een code die nog niet in je data zit kun je ook handmatig typen en toevoegen.

!!! warning "Sleutelruimtes van de twee sporen overlappen niet (#238)"
    Het cumulatieve spoor keyt op Isatcodes, het individuele spoor op namen. Eén sleutel kan daardoor maar één van beide sporen matchen. Draai je `-d both`, dan grijpt een Isatcode-sleutel wél aan in het cumulatieve spoor maar niet in het individuele — je krijgt hierover een **waarschuwing**. Tot #238 is opgelost is er geen sleutel die beide sporen tegelijk bedient.

!!! info "Guard tegen stille misconfiguratie (#258)"
    Vóór de voorspelling controleert de pipeline of elke `numerus_fixus`-sleutel voorkomt in de programmakolom. Matcht een sleutel **geen enkel** geladen spoor (typefout of verkeerd formaat), dan **stopt de pipeline met een harde fout** — een niet-matchende sleutel wordt nooit meer stil genegeerd. Zie [validatie](validatie.md#numerus-fixus-sleutels).

## `institution_filter` — beperk de teldata tot één of meer instellingen

De landelijke Studielink-teldata bevat rijen van **álle** instellingen (elke Brincode staat in de kolom `Korte naam instelling`). Met `institution_filter` beperk je de pipeline tot je eigen instelling(en), zodat de modellen niet op andermans instroom trainen.

```json
{
    "institution_filter": ["21PC"]
}
```

- **Type:** lijst van instellingscodes (Brincodes, bijv. `"21PC"`) of leesbare instellingsnamen — precies zoals ze in de kolom `Korte naam instelling` staan.
- **Standaard (`[]`):** geen filter — **alle instellingen** in de data worden meegenomen. Dit is het backwards-compatibele default-gedrag.
- Meerdere instellingen: `["21PC", "00IC"]`.
- In de [GUI](gui.md) kies je precies **één** instelling, op naam (bijv. *Rijksuniversiteit Groningen*); de GUI slaat de Brincode op. De namen komen uit de openbare DUO-lijst *Instellingen hbo en wo*, die met het package wordt meegeleverd. Meerdere instellingen stel je in via het JSON-tabblad of de CLI (`--institution`).

Het filter grijpt aan op **load-tijd**, vóór preprocessing, zodat zowel de training als de voorspelling op de gekozen instelling(en) draaien.

!!! info "Welke sporen worden gefilterd?"
    Alleen sporen die een instellingskolom dragen — dat is het **cumulatieve spoor** (de landelijke teldata). Het **individuele spoor** is doorgaans de eigen aanmeldexport van één instelling en heeft geen instellingskolom; daar is het filter een no-op. Het studentaantallenbestand (`student_count`) wordt eveneens verondersteld al instelling-specifiek te zijn.

!!! warning "Onbekende instelling faalt hard"
    Komt een opgegeven code in het geheel niet voor in de data, dan stopt de pipeline met een duidelijke foutmelding (en de lijst van beschikbare instellingen) in plaats van stil een lege dataset te verwerken. Komt een code wél gedeeltelijk voor, dan zie je een waarschuwing voor de ontbrekende codes.

Je kunt deze config-waarde op de commandline overschrijven met de vlag [`--institution`](aan-de-slag.md#-institution) — handig om snel voor één instelling te draaien zonder de config aan te passen.

## `model_config.cwf_params` — het CWF-model

De parameters van het [CWF-model](methodologie/cwf.md), het standaardmodel. De standaardwaarden zijn een goed startpunt. Twee sleutels zijn het waard om na te lopen voor je eigen instelling:

- **`year_weight_overrides`**: zat er een uitzonderlijk jaar in je historie (bijv. een coronajaar)? Geef het een lager gewicht, bijv. `{"2021": 0.5}`.
- **`predefined_priors`**: start er een nieuwe opleiding zonder historie? Geef de verwachte instroom per examentype en herkomst op. Zonder prior leunt de prognose volledig op vergelijkbare opleidingen en krijgt hij label Rood.

```json
"model_config": {
    "cwf_params": {
        "year_weight_overrides": { "2021": 0.5 },
        "predefined_priors": { "34567": { "Bachelor": { "NL": 40, "EER": 10 } } }
    }
}
```

Alle parameters, met hun betekenis, staan in de [referentie](configuratie-referentie.md#cwf_params). Ongeldige waarden of onbekende sleutels stoppen de run met een foutmelding. In de [grafische interface](gui.md) bewerk je de belangrijkste parameters via de kaart *CWF-model*.

!!! note "Alleen voor het ensemble (`-d b`)"
    De twee secties hieronder sturen het ensemble van het cumulatieve en individuele spoor. Draai je het CWF-model (de standaard), dan hebben ze geen effect.

## `ensemble_override_cumulative` — ensemble-uitzondering per opleiding

Een lijst van opleidingsnamen (op `Croho groepeernaam`) waarvoor de ensemble-logica altijd het SARIMA-cumulatief model gebruikt, ongeacht weeknummer of examentype.

```json
{
    "ensemble_override_cumulative": [
        "B Geneeskunde",
        "B Biomedische Wetenschappen",
        "B Tandheelkunde"
    ]
}
```

Gebruik dit voor opleidingen met een numerus fixus of een sterk afwijkend aanmeldpatroon waarbij het cumulatieve SARIMA-model aantoonbaar beter presteert. Lege lijst (`[]`) schakelt de uitzondering uit voor alle opleidingen.

De waarden in de demo-configuratie zijn Radboud-specifiek. **Vervang of maak deze lijst leeg voor je eigen instelling.**

!!! tip "In de grafische interface bewerk je deze lijst via een kaart"
    Werk je via de [grafische interface](gui.md), dan biedt de tab **Geavanceerd** een kaart *Ensemble-uitzondering* met dezelfde zoekbare opleiding-keuzelijst als bij *Numerus fixus*. Anders dan bij numerus fixus accepteert deze keuzelijst zowel een Isatcode als een vrij getypte opleidingsnaam, omdat deze sectie historisch op de naam kan keyen.

## `exclude_from_combined` — uitsluiting van combined-modus

Een lijst van opleidingsnamen (op `Croho groepeernaam`) die worden overgeslagen in de combined-modus (`-d both`). Opleidingen op deze lijst worden niet meegenomen in de combined-voorspelling.

```json
{
    "exclude_from_combined": [
        "M Educatie in de Mens- en Maatschappijwetenschappen"
    ]
}
```

Gebruik dit voor opleidingen waarvoor de combined-modus aantoonbaar slechter werkt dan het cumulatieve spoor alleen. Lege lijst schakelt de uitsluiting uit.

De waarde in de demo-configuratie is Radboud-specifiek. **Vervang of maak deze lijst leeg voor je eigen instelling.**

!!! tip "In de grafische interface bewerk je deze lijst via een kaart"
    Werk je via de [grafische interface](gui.md), dan biedt de tab **Geavanceerd** een kaart *Uitgesloten van combined-modus* met dezelfde zoekbare opleiding-keuzelijst (Isatcode of vrij getypte naam).

## `error_reporting` — foutmeldingen delen

Of studentprognose bij een crash een technische foutmelding (zonder data) naar CEDA stuurt. Standaard **uit**: er wordt alleen iets verstuurd met `"consent": true`.

```json
{
    "error_reporting": {
        "consent": null
    }
}
```

| Sleutel | Waarde | Betekenis |
|---|---|---|
| `consent` | `null` / `true` / `false` | `null` = nog niet gekozen: de CLI vraagt het één keer in een terminal, de GUI zolang er nog geen keuze is. `true` = delen, `false` = niet delen. Alleen `true` verstuurt iets. |

Het ontvangstadres (de DSN) is geen instelling: het staat in de code van studentprognose. Een ander adres komt dus met een nieuwe versie van het pakket, voor alle projecten tegelijk.

Je hoeft dit bestand niet met de hand aan te passen: `studentprognose --foutmeldingen aan|uit` en de schakelaar in de GUI doen het voor je. Voor geautomatiseerde runs zonder terminal zet je `"consent": true` of `false` vooraf zelf in het bestand. Wat er precies wel en niet wordt verstuurd, staat op [Foutmeldingen delen](foutmeldingen.md).

## Overige secties (referentie)

Alle secties met **Zelden** of **Nee** in de tabel hierboven — paden, kolomnamen, modelparameters, validatiedrempels, ensemble-gewichten — staan op de aparte pagina **[Configuratie — referentie](configuratie-referentie.md)**. Je hebt ze voor een gewone run niet nodig.

!!! tip "`validation.telbestand` en de JSON-tab zijn ook via de grafische interface bewerkbaar"
    In de [grafische interface](gui.md) biedt de tab **Geavanceerd** een kaart *Validatie — telbestand* voor het scheidingsteken, de programmakolom, de toegestane herkomstcodes en de verplichte kolommen van `validation.telbestand` (zie [Configuratie — referentie](configuratie-referentie.md#validation-validatiedrempels-overschrijven)). Secties zonder eigen formulierkaart — zoals `model_features`, `columns` of `cumulative_input` — bewerk je rechtstreeks in het tabblad **JSON**; die is schrijfbaar en valideert vóór het opslaan.

