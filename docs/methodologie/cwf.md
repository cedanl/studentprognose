# CWF-model (confidence-weighted forecast)

!!! abstract "In het kort"
    - **Wat het doet:** voorspelt de eindinstroom per opleiding × herkomst × examentype rechtstreeks uit de cumulatieve vooraanmeldingen, met een **predictie-interval** en een **betrouwbaarheidslabel** (Groen/Oranje/Rood).
    - **Vertrouw het als:** de opleiding een paar jaar historie heeft, de aanmeldcyclus ver gevorderd is en het label Groen of Oranje is.
    - **Wees voorzichtig als:** het label Rood is, het nog vroeg in de cyclus is, de opleiding nieuw is of numerus fixus heeft.
    - **Plaats in de tool:** het standaardmodel (`studentprognose` zonder `-d`, of `-d cwf`). Het staat los van het ensemble en heeft alleen telbestanden en de oktobertelling nodig.

!!! tip "Uitgebreide versie — Jupyter notebook"
    Een uitvoerbare versie die het model stap voor stap narekent (pijplijn, vulgraad, ratiofactor, prior, interval, label en een backtest over meerdere jaren) staat in [`notebooks/02_cwf_model.ipynb`](https://github.com/cedanl/studentprognose/blob/main/notebooks/02_cwf_model.ipynb).

Het CWF-model is gebaseerd op het model van Radboud Institutional Research (MIT-licentie; zie `NOTICE`). Studentprognose neemt de methode over en maakt hem configureerbaar voor elke instelling.

## Wat doet het?

Het model beantwoordt per combinatie één vraag: *welk deel van de mensen die op dit moment in de pijplijn zitten, schrijft zich straks echt in?* De pijplijn is het aantal gewogen vooraanmelders plus de inschrijvingen in de voorspelweek.

De voorspelling combineert twee schattingen:

1. **Het ratiosignaal.** De huidige pijplijn maal de *ratiofactor*. Die factor is de verhouding *instroom / pijplijn* in dezelfde week van eerdere jaren, met recente jaren zwaarder gewogen.
2. **De prior.** Een schatting die alleen naar de gerealiseerde instroom kijkt. Meestal is dat de instroom van vorig jaar; bij een duidelijke trend wordt een deel van die trend doorgetrokken, en bij een uitschieter wordt een gewogen gemiddelde genomen.

Hoeveel gewicht het ratiosignaal krijgt, hangt af van de **vulgraad**: welk deel van zijn uiteindelijke aanmeldpiek een opleiding in eerdere jaren op dit moment al had bereikt. Vroeg in de cyclus is de pijplijn nog klein en leunt de voorspelling op de prior. Laat in de cyclus bepaalt het ratiosignaal de voorspelling. Is de ratiofactor zelf onrustig (grote spreiding tussen jaren, weinig jaren), dan krijgt hij minder gewicht, ook laat in de cyclus. Het gebruikte gewicht staat per prognose in de kolom `cwf_gewicht` van de uitvoer.

Met dat gewicht reken je ook uit wat extra aanmeldingen doen: 10% meer pijplijn verandert de prognose met `cwf_gewicht` × `cwf_ratiofactor` × 10% van de pijplijn. De schuif *Wat als* in de [grafische interface](../gui.md#een-opleiding-bekijken) doet precies dat. Het is een gevoeligheidstest: marge, label en de grens van een numerus fixus veranderen niet mee.

??? note "De formules"
    Met $P$ de pijplijn (gewogen vooraanmelders + inschrijvingen) in de voorspelweek en $N_j$ de gerealiseerde instroom in jaar $j$:

    **Ratiofactor** (recency-gewogen geometrisch gemiddelde):

    $$R = \exp\Big(\sum_j w_j \log \frac{N_j}{P_j}\Big), \qquad w_j \propto e^{-\alpha\,(j_{\max} - j)}$$

    **Voorspelling:**

    $$\hat{y} = s \cdot (P \cdot R) + (1 - s) \cdot \text{prior}$$

    waarbij $s$ = vulgraad × $\min(1, \text{betrouwbaarheid}_R / 0.3)$.

    Bij weinig eigen jaren wordt $R$ in log-ruimte naar de ratio van vergelijkbare opleidingen getrokken, met eigen gewicht $n/(n+k)$ ($k$ = `pool_shrinkage_k`, standaard 3).

### Vergelijkbare opleidingen ("de pool")

Heeft een opleiding weinig eigen historie, dan leent het model van opleidingen met dezelfde herkomst en hetzelfde examentype. Dat gebeurt alleen met opleidingen die qua ratio (binnen 15%) en qua grootte (binnen een factor 2) vergelijkbaar zijn. Numerus-fixusbachelors lenen niet van andere opleidingen. Gewone bachelors lenen niet van numerus-fixusopleidingen.

### Predictie-interval

Het 95%-interval is een mengsel van twee schattingen:

- **Jaar-op-jaar:** hoe sterk de gerealiseerde instroom van deze combinatie van jaar tot jaar schommelt, gemeten als percentage en als aantal studenten. Hiervoor gebruikt het model alle beschikbare jaren met studentaantallen.
- **Trackrecord:** hoe ver het model er in eerdere jaren in dezelfde week naast zat. Dat wordt gemeten met *leave-one-out*: elk eerder jaar wordt voorspeld met alleen de andere jaren. Fouten van vergelijkbare opleidingen tellen mee, maar minder zwaar dan de eigen fouten.

Vroeg in de cyclus domineert het jaar-op-jaar-interval, laat in de cyclus het trackrecord. Daarnaast gelden drie regels:

- Het interval ligt aan elke kant minstens twee studenten van de prognose.
- Bij een vrijwel voltooide cyclus ligt de bovengrens nooit boven *ongewogen aanmelders + inschrijvingen*: meer mensen zijn er niet.
- Is er te weinig historie voor beide schattingen, dan valt het model terug op een interval dat alleen de toevalsvariatie van het verwachte aantal weergeeft (Poisson). Dat interval is een ondergrens voor de werkelijke onzekerheid.

### Betrouwbaarheidslabel

| Label | Betekenis | Wanneer |
|-------|-----------|---------|
| **Groen** | Zeer waarschijnlijk solide | Vulgraad ≥ 0,9, en in alle eerdere jaren zat het model op dit moment binnen ±16% (gemiddeld binnen ±8%) |
| **Oranje** | Bruikbare indicatie | Alles tussen Groen en Rood |
| **Rood** | Alleen een indicatie | Geen eigen historie, minder dan 3 eigen backtestjaren, vulgraad < 0,2, of een eerder jaar waarin het model er meer dan een factor 2 naast zat |

Een label houdt zich iets langer vast als het vorige week ook al zo was (hysterese). Zo springt een prognose niet elke week heen en weer tussen twee kleuren door een kleine verandering. De harde voorwaarden voor Rood en de drempels voor de vulgraad gelden altijd.

## Waarom deze aanpak?

1. **Eén getal plus een onzekerheidsmaat.** Beleidsmakers vragen niet alleen "hoeveel?", maar ook "hoe zeker?". Het interval en het label maken dat expliciet per prognose.
2. **Robuust bij weinig data.** Ratio's worden gemiddeld in log-ruimte (geometrisch gemiddelde), zodat één afwijkend jaar de schatting niet domineert. Dunne historie wordt aangevuld met vergelijkbare opleidingen.
3. **Geen look-ahead.** De vulgraad van een jaar is alleen berekend uit eerdere jaren. Een backtest gebruikt dus dezelfde informatie die het model live zou hebben gehad.
4. **Weinig data nodig.** Alleen de telbestanden en de oktobertelling; geen individuele aanmelddata.

Alternatieven die zijn overwogen staan in de andere sporen: een tijdreeks + regressie (cumulatief spoor) leert complexere patronen maar heeft meer historie nodig en levert geen interval op. Het eenvoudige [ratio-model](ratio-model.md) is transparant maar weegt jaren gelijk, kent geen prior en geen onzekerheid.

### Vergelijking met het cumulatieve spoor

Het CWF-model en het [cumulatieve spoor](sarima.md) gebruiken dezelfde invoer (telbestanden, met de oktobertelling als leerdoel), maar kiezen een andere route:

| | CWF-model (standaard) | Cumulatief spoor (`-d c`) |
|---|---|---|
| **Route** | Eén stap: pijplijn nu × verhouding instroom/pijplijn in eerdere jaren, gemengd met een prior | Twee stappen: SARIMA trekt de aanmeldcurve door naar week 38, XGBoost vertaalt die naar inschrijvingen |
| **Onzekerheid** | 95%-predictie-interval en label per prognose | Puntprognose; onzekerheid alleen achteraf via MAE/MAPE |
| **Vroeg in de cyclus** | Leunt bewust op de prior (meestal de instroom van vorig jaar) en zegt dat met een Rood label | Extrapoleert een korte curve over veel weken; de fout groeit met de horizon zonder dat de output dat laat zien |
| **Weinig historie** | Leent van vergelijkbare opleidingen (de pool) | Leert per opleiding; weinig jaren geeft een zwakke fit |
| **Uitlegbaarheid** | Elke prognose is terug te rekenen naar vier getallen | Model-interne patronen (SARIMA-parameters, XGBoost-features) |
| **Backtest** | `studentprognose benchmark -d cwf` (zonder look-ahead) | `-sk` en `benchmark -d c` |

Welk model op jouw data het kleinst fout heeft, is vooraf niet te zeggen: het cumulatieve spoor heeft meer vrijheid om patronen per opleiding te leren, maar heeft daar ook meer historie voor nodig. Vergelijk beide daarom op je eigen afgeronde jaren met `benchmark` en het dashboard. Let er daarbij op dat beide routes aannemen dat het aanmeldverloop lijkt op dat van eerdere jaren; een verschoven deadline treft ze allebei.

## Aannames

- **De conversie van pijplijn naar instroom is per opleiding redelijk stabiel** in dezelfde week van verschillende jaren.
- **De aanmeldcyclus verloopt elk jaar ongeveer even snel.** De vulgraad gaat ervan uit dat een opleiding in week *w* ongeveer even ver is als in eerdere jaren.
- **Inschrijvingen nemen de plaats in van aanmelders.** Na de aanmelddeadline worden vooraanmelders inschrijvingen; de pijplijn (gewogen + inschrijvingen) blijft dan ongeveer gelijk. Data waarin inschrijvingen ontbreken, maakt late weken onbetrouwbaar.
- **Herkomst *Onbekend* is gelijk verdeeld** over NL, EER en Niet-EER (uit te zetten met `redistribute_unknown_origin`).

## Wanneer vertrouw je het niet?

- **Vroeg in de cyclus** (lage vulgraad): de prognose is dan vooral de instroom van vorig jaar. Het label is dan Rood.
- **Korte historie in je data:** het eerste jaar krijgt geen prognose, en zolang een opleiding minder dan drie eigen backtestjaren heeft, is het label Rood. Lever daarom zo veel mogelijk jaren telbestanden én oktobertelling aan.
- **Nieuwe opleidingen zonder historie:** het model leunt volledig op vergelijkbare opleidingen. Stel indien mogelijk een verwachte instroom in via `cwf_params.predefined_priors`; dan zoekt het model opleidingen die op die verwachting lijken.
- **Numerus fixus:** de instroom wordt door de capaciteit bepaald. Het model kapt de som van de prognoses en bovengrenzen af op het plafond, maar weet niets van loting of selectie.
- **Systematische verschuivingen in de aanmelddata,** zoals een jaarlijkse opschoning van onafgeronde aanmeldingen of een ander moment waarop inschrijvingen worden geboekt. Het model vergelijkt dezelfde kalenderweek tussen jaren. Valt zo'n verschuiving niet elk jaar in dezelfde week, dan vergelijkt het appels met peren. Wees daarom extra kritisch in de weken waarin dat bij je instelling speelt.
- **Uitzonderlijke jaren in de historie** (bijv. een coronajaar). Geef die een lager gewicht met `cwf_params.year_weight_overrides`, bijvoorbeeld `{"2021": 0.5}`.

!!! warning "Demodata"
    De meegeleverde demodata is synthetisch: elke opleiding loopt van week 40 t/m week 38. De aantallen vóór de eerste stand van 21 aanmeldingen zijn teruggerekend. Na 1 mei dalen de openstaande aanmeldingen geleidelijk naar 0, omdat ze worden omgezet in inschrijvingen. Die inschrijvingen staan niet in de demodata. Verder in de zomer worden de prognoses en intervallen op de demodata daarom steeds minder betrouwbaar. Groene labels verschijnen vanaf ongeveer week 16. Trek uit de prestaties op de demodata geen conclusies over je eigen data.

## Relatie tot andere modellen

Het CWF-model is het **standaardmodel** van de tool. Het oorspronkelijke model, met het [cumulatieve](sarima.md) en het [individuele](individueel.md) spoor en het [ensemble](ensemble.md) dat ze combineert, blijft beschikbaar via `-d c`, `-d i` en `-d b`. CWF maakt geen deel uit van het ensemble: het is een alternatief, geen extra ingrediënt.

Wanneer kies je toch een ander model?

- **Geen oktobertelling:** het CWF-model kan dan niets voorspellen (de run stopt met een melding). Het [individuele spoor](individueel.md) (`-d i`) leert van de inschrijfstatus per aanmelder en werkt dan wel.
- **Vergelijkbaarheid met eerdere rapportages** die op het ensemble zijn gebaseerd.
- **Een backtest laat zien dat een ander model het op jouw opleidingen duidelijk beter doet**: zie de vergelijking hierboven.

Vergelijk de modellen op je eigen data met `studentprognose benchmark -d cwf` (zie [Benchmarks](benchmarks.md)) en het dashboard.

## Implementatie

- `src/studentprognose/models/cwf.py`: puntvoorspelling, parameters (`CWFParams`) en het betrouwbaarheidslabel.
- `src/studentprognose/models/cwf_interval.py`: het predictie-interval.
- `src/studentprognose/strategies/cwf.py`: de datavoorbereiding (vulgraad, herkomst *Onbekend*), de selectie van vergelijkbare opleidingen en de numerus-fixuscorrectie.

Alle parameters staan in `model_config.cwf_params`; zie de [configuratiereferentie](../configuratie-referentie.md#cwf_params).
