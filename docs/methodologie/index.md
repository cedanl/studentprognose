# Methodologie

Deze sectie legt per model uit **hoe het werkt**, **waarom deze keuze is gemaakt** en **wanneer je de output kritisch moet beoordelen**.

!!! abstract "In het kort"
    - **Wat je hier vindt:** per model hoe het werkt, waarom die keuze is gemaakt, en wanneer je de output kritisch moet beoordelen.
    - **Hoofdmodel: CWF.** Het [CWF-model](cwf.md) is de standaard. Het voorspelt de eindinstroom uit de huidige aanmeldpijplijn en de verhouding pijplijn → instroom in eerdere jaren, en geeft per prognose een predictie-interval en een betrouwbaarheidslabel.
    - **Alternatieve route: cumulatief, individueel en ensemble.** Het oorspronkelijke model met een cumulatief spoor (telbestanden), een individueel spoor (per-student data) en een ensemble dat ze combineert. Nog nuttig zonder oktobertelling (individueel spoor), voor vergelijking met eerdere prognoses en voor backtesten met `-sk`.

## Hoofdmodel: CWF

| Model | Pagina | Rol in de pipeline |
|-------|--------|--------------------|
| CWF-model (confidence-weighted forecast) | [CWF-model](cwf.md) | Eindinstroom uit pijplijn × recency-gewogen ratio, met predictie-interval en betrouwbaarheidslabel (standaard, `-d cwf`) |

**Waarom is CWF de standaard?** Beleidsmakers vragen niet alleen *hoeveel*, maar ook *hoe zeker*. Het CWF-model beantwoordt beide per prognose, met een interval dat op het eigen trackrecord van het model is gebaseerd. Het heeft daarnaast minder data nodig (telbestanden en de oktobertelling, geen individuele aanmelddata), werkt zonder look-ahead, en blijft begrijpelijk: elke prognose is terug te rekenen naar pijplijn, ratiofactor, prior en vulgraad. Het cumulatieve spoor leert complexere patronen, maar levert een puntprognose zonder onzekerheidsmaat; zie [CWF-model → Waarom deze aanpak?](cwf.md#waarom-deze-aanpak) voor de afweging.

## Cumulatief, individueel en ensemble

| Model | Pagina | Rol in de pipeline |
|-------|--------|--------------------|
| Individueel model (classifier + SARIMA) | [Individueel model](individueel.md) | End-to-end spoor: kans per student → geaggregeerde curve → extrapolatie naar week 38 |
| SARIMA / ETS / Theta / AutoARIMA | [Tijdreeksmodellen](sarima.md) | Tijdreeksextrapolatie op basis van historische aanmeldpatronen |
| XGBoost classifier | [XGBoost](xgboost.md) | Kans per individuele student dat deze zich inschrijft |
| XGBoost / Ridge / Random Forest | [Regressiemodellen](xgboost.md) | Vertaling van vooraanmelders naar verwachte inschrijvingen |
| Ratio-model | [Ratio-model](ratio-model.md) | Eenvoudige historische ratio als referentiemodel |
| Ensemble | [Ensemble](ensemble.md) | Gewogen combinatie van bovenstaande modellen |

Twee termen die in de tabel terugkomen: een **geaggregeerde curve** ontstaat door de losse voorspellingen op te tellen tot één wekelijkse lijn per opleiding, en **extrapolatie** is het doortrekken van die lijn naar het einde van het jaar (week 38).

Het cumulatieve spoor is configureerbaar: via `model_config.cumulative_timeseries` en `model_config.cumulative_regressor` in de [configuratie](../configuratie-referentie.md#cumulative_timeseries) kies je welk tijdreeksmodel en welk regressiemodel wordt gebruikt.

**Wanneer gebruik je deze route nog?**

- **Geen oktobertelling.** Het individuele spoor (`-d i`) leert van de inschrijfstatus per aanmelder en is dan het enige model dat een prognose kan maken. Het CWF-model en het cumulatieve spoor leren allebei van de instroom van eerdere jaren.
- **Vergelijken met eerdere prognoses** die met het ensemble zijn gemaakt, zodat een modelwissel niet als trendbreuk in je rapportage verschijnt.
- **Backtesten met `-sk`** of **hyperparameters afstemmen** met `tune`; het CWF-model backtest met `studentprognose benchmark -d cwf`.

[Benchmarks](benchmarks.md) vergelijkt alternatieve modellen binnen beide routes op je eigen data.

## Datasporen

```mermaid
flowchart LR
    SL["Studielink\ntelbestanden"] --> CWF["CWF-model\n(-d cwf, standaard)"]
    OKT["Oktobertelling"] --> CWF
    SL --> CUM["Cumulatief spoor\n(-d c)"]
    OKT --> CUM
    SIS["Osiris / Usis\nper-student"] --> IND["Individueel spoor\n(-d i)"]
    CUM & IND --> ENS["Ensemble\n(-d b)"]
```

Het [CWF-model](cwf.md) gebruikt de telbestanden en de gerealiseerde instroom uit de oktobertelling, en levert zelf een prognose met onzekerheidsmarge. Het maakt geen deel uit van het ensemble.

Het cumulatieve spoor gebruikt dezelfde twee bronnen: de telbestanden als invoer, de oktobertelling als leerdoel. Het individuele spoor heeft alleen per-student data nodig; het leert van de inschrijfstatus per aanmelder. De twee sporen zijn bewust onafhankelijk van elkaar ontworpen zodat instellingen met maar één van beide bronnen toch een voorspelling kunnen maken. Een end-to-end uitleg van het individueel spoor staat op [Individueel model](individueel.md).

### Welk model draait per modus?

| Modus | CWF | SARIMA | XGBoost | Ratio | Ensemble-samenvoeging |
|-------|:---:|:------:|:-------:|:-----:|:---------------------:|
| `-d cwf` (standaard) | ✅ | ❌ | ❌ | ❌ (eigen ratiofactor) | ❌ |
| `-d c` | ❌ | ✅ | ✅ (regressor) | ✅ | ❌ (twee losse kolommen) |
| `-d i` | ❌ | ✅ | ✅ (classifier) | ❌ | ❌ |
| `-d b` | ❌ | ✅ | ✅ | ✅ | ✅ |

Alleen in `-d b` worden `SARIMA_individual` en `SARIMA_cumulative` samengevoegd tot één `Ensemble_prediction`; in `-d c` blijven het twee losse outputkolommen en in `-d i` is er maar één spoor en dus niets om te combineren. Zie [Ensemble](ensemble.md) voor de gewichtenlogica.

De twee figuren hieronder tonen de alternatieve route; hoe het CWF-model van pijplijn naar prognose komt staat op [CWF-model](cwf.md) en in het [rekenvoorbeeld](../aan-de-slag.md#wat-voorspelt-w-16-y-2024).

<iframe src="../assets/plots/pipeline_cumulative.html" width="100%" height="1020" frameborder="0" style="border-radius: 8px;"></iframe>

*Cumulatief spoor: wekelijkse telbestanden → SARIMA-extrapolatie → XGBoost regressor → voorspelde studenten (demodata)*

<iframe src="../assets/plots/pipeline_individual.html" width="100%" height="1020" frameborder="0" style="border-radius: 8px;"></iframe>

*Individueel spoor: per-student records → XGBoost classifier → ΣP = verwacht cohort (demodata)*

## Verhouding tot de Radboud-implementatie

De methodologie op deze pagina's komt voort uit het model dat oorspronkelijk bij Radboud is ontwikkeld; zie [In de praktijk](../index.md#in-de-praktijk) op de homepagina voor de achtergrond. Voor de methodologie is één ding van belang: modelkeuzes (features, parameters, gewichten) zijn dezelfde als in de Radboud-implementatie en worden hier per pagina onderbouwd, terwijl Radboud-specifieke configuratie (faculteitsnamen, programma-lijsten) uit de gedeelde code is gehaald en per instelling wordt ingevuld via `configuration.json`.

## Aannames en beperkingen

- Alle modellen leren van historische patronen. **Structurele breuken** (bijv. nieuwe opleiding, COVID-jaar) worden niet automatisch gedetecteerd. Bij het CWF-model kun je zo'n jaar een lager gewicht geven met `cwf_params.year_weight_overrides`.
- Het CWF-interval is gebaseerd op eerdere jaren. Valt de werkelijkheid buiten alles wat het model eerder zag, dan is ook het interval te smal.
- Ensemble-gewichten worden bepaald op historische fouten; een model dat in het verleden goed presteerde krijgt meer gewicht, ook al is de situatie veranderd.
- De SARIMA-parameters zijn per opleiding gefixed. Bij opleidingen met weinig historische data is de modelfit minder betrouwbaar.

## Dashboard-visualisatie

Na het opslaan van de resultaten genereert de pipeline (met `--dashboard`) een interactief dashboard per modus; bij een standaardrun de CWF-pagina en het eindoverzicht. Het dashboard laat per model zien hoe groot de fout is (per opleidingsgrootte, examentype, herkomst en opleiding), of het model een naïeve voorspelling verslaat, en hoeveel vertrouwen de prognose per opleiding verdient. Alle cijfers zijn ook per herkomstgroep (NL, EER, niet-EER) te bekijken. Het wordt opgeslagen als zelfstandig HTML-bestand onder `data/output/visualisations/`. Zie [Output lezen](../output-begrijpen.md#interactief-dashboard) voor details.
