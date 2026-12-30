# Studentprognose

**Studentprognose** voorspelt hoeveel eerstejaars zich uiteindelijk inschrijven — maanden vooruit, op basis van je eigen (voor)aanmelddata. Het is een open-source tool van CEDA/Npuls. Het standaardmodel, het **CWF-model**, geeft per opleiding niet alleen een verwacht aantal, maar ook een **bandbreedte** (95%-predictie-interval) en een **betrouwbaarheidslabel** (Groen/Oranje/Rood): je ziet meteen hoe zwaar je op elke prognose kunt leunen.

<iframe src="assets/plots/whatif_cwf.html" width="100%" height="520" frameborder="0" style="border-radius: 8px;"></iframe>

*Van de aanmeldingen op een peilmoment naar een prognose met interval en label — rekenvoorbeeld op synthetische data. Zie [Draaien & CLI](aan-de-slag.md#wat-voorspelt-w-16-y-2024) voor de uitleg.*

## Snel beginnen

```bash
uv tool install studentprognose   # zie Installeren voor uv/pip/Windows
studentprognose init              # projectmap aanmaken + optioneel demodata downloaden
studentprognose -y 2024 -w 6      # eerste prognose (CWF-model, de standaard)
```

`init` vraagt of je **demodata** wilt downloaden (8 MB) zodat je direct kunt starten zonder eigen data. Details in **[Installeren](installeren.md)** en de **[Snelstart](snelstart.md)** (5 minuten).

## Wat doet de tool?

Je kiest een **peilweek** en een **collegejaar**, en de tool geeft een prognose van het uiteindelijke aantal inschrijvingen. Standaard doet het [CWF-model](methodologie/cwf.md) dat: het kijkt welk deel van de mensen die nu in de aanmeldpijplijn zitten zich in eerdere jaren echt inschreef, en hoe zeker die verhouding is.

| Model | Vlag | Databron | Wat het doet |
|-------|------|----------|--------------|
| **CWF** (standaard) | `-d cwf` | Studielink-telbestanden + oktobertelling | Voorspelt de eindinstroom met een predictie-interval en een betrouwbaarheidslabel (Groen/Oranje/Rood) |

De oorspronkelijke modellen blijven beschikbaar, bijvoorbeeld om te vergelijken met eerdere prognoses of als je geen oktobertelling hebt (dan werkt alleen het individuele spoor):

| Model | Vlag | Databron | Wat het doet |
|-------|------|----------|--------------|
| Cumulatief | `-d c` | Studielink-telbestanden + oktobertelling | Trekt de aanmeldcurve door met SARIMA en vertaalt die met XGBoost naar inschrijvingen |
| Individueel | `-d i` | Osiris/Usis per student | Schat per aanmelder de inschrijfkans, telt die op |
| Beide | `-d b` | Alle bronnen | Combineert het cumulatieve en individuele spoor tot één ensemble-voorspelling |

Zie [Methodologie](methodologie/index.md) voor de uitleg per model en [Begrippen](begrippen.md) voor onbekende termen.

## Zo ziet de output eruit

Naast Excel-bestanden genereert de tool desgewenst interactieve dashboards (`--dashboard`):

![CWF-dashboard met de tegels per betrouwbaarheidslabel, hoe vaak de instroom binnen de marge viel en de tabel met prognose en marge per opleiding en herkomst](assets/cwf-dashboard.png)

Zie [Output lezen](output-begrijpen.md) voor uitleg van elk cijfer en wanneer je een prognose wel of niet moet vertrouwen.

## Voor wie is deze documentatie?

Voor **data-analisten en onderzoekers** bij Nederlandse onderwijsinstellingen. Je hebt géén machine learning-expertise nodig. De focus ligt niet alleen op *hoe* je de tool gebruikt, maar ook op *waarom* het model werkt zoals het werkt — inclusief aannames, beperkingen en wanneer je de output kritisch moet interpreteren.

!!! tip "Liever experimenteren dan lezen?"
    In [`notebooks/`](https://github.com/cedanl/studentprognose/tree/main/notebooks) staan acht **uitvoerbare** Jupyter-notebooks die de methodologie stap-voor-stap doorlopen op de demodata: `00`–`03` over het aanbevolen CWF-model (van overzicht tot output lezen), `04`–`07` als verdieping op de andere sporen. Zie de [notebooks-README](https://github.com/cedanl/studentprognose/blob/main/notebooks/README.md).

## In de praktijk

Dit model is oorspronkelijk ontwikkeld door **Radboud Universiteit** en vervolgens samen met CEDA open source gemaakt. VOX Nijmegen schreef hierover: [*De universiteit heeft nu haar eigen glazen bol*](https://www.voxweb.nl/nieuws/de-universiteit-heeft-nu-haar-eigen-glazen-bol-nieuw-model-voorspelt-toekomstige-instroom-van-studenten).

!!! info "Verhouding tot de Radboud-implementatie"
    De productie-implementatie van Radboud draait intern en is niet publiek. Deze CEDA-versie is de publieke, generieke variant: dezelfde methodologie, maar zonder Radboud-specifieke configuratie. Methodologische keuzes zijn hier gedocumenteerd, en Radboud-specifieke logica is generiek gemaakt zodat andere instellingen er direct mee aan de slag kunnen.
