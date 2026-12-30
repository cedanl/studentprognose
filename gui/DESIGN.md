# GUI-design system

Deze stijlgids is de referentie voor álle GUI-pagina's (#272). Elke feature-issue
(#266–#271) bouwt hiertegen. Doel: één coherent geheel dat aanvoelt als een
doordacht product, met duidelijke stappen en een gelikt eindoverzicht.

Wijzig tokens in `gui/theme.py`, niet los in pagina's. Gebruik de componenten uit
`gui/components/states.py` in plaats van states per pagina opnieuw te bouwen.

## 1. Navigatiestructuur

Er is één navigatie: de zijbalk (`layout._drawer`), gevoed door `gui/nav.py`. Hij
toont de vier stappen in volgorde (Project → Configuratie → Uitvoeren →
Resultaten), met een vinkje bij wat klaar is, plus de losse tools. Zet geen tweede
stap-indicator of terugknop op een pagina. Onder 1024 px gaat de zijbalk dicht en
opent hij met de menuknop.

**Toegankelijkheidsregels voor navigatie-items:**

| Situatie | Weergave |
|----------|----------|
| Pagina bestaat en project gekozen | Actief, klikbaar |
| Pagina nog niet gebouwd | Uitgeschakeld, tooltip "Nog in ontwikkeling" |
| Pagina vereist project, maar geen project gekozen | Uitgeschakeld, tooltip "Kies eerst een project (stap 1)" |

Zo ziet de gebruiker altijd de volledige flow, zonder ooit in een 404 te lopen.

## 2. Kleur & typografie — Npuls-huisstijl

Bron van de tokens: `gui/theme.py`. Globale opmaak (lettertype, knoppen, kaarten,
tabellen, labels) staat in `gui/components/style.py`. Een test bewaakt dat er buiten
`theme.py` geen losse kleurcodes staan (`tests/gui/test_icons.py`).

| Token | Waarde | Gebruik |
|-------|--------|---------|
| `PRIMARY` / `ACCENT` | `#3D68EC` (npuls-blauw) | Knoppen, links, actieve navigatie, de prognose |
| `HIGHLIGHT` | `#DD784B` (npuls-oranje) | Woordmerk |
| `NPULS_PINK`, `NPULS_YELLOW`, `TINT_*` | roze, geel en lichte tinten | Hero, tegels en vlakken achter tekst |
| `POSITIVE` | `#00AF81` (npuls-groen) | Gelukt, compleet |
| `WARNING` | `#F4D74B` (npuls-geel) | Let op; alleen als vlak of icoon, nooit als tekst |
| `NEGATIVE` | `#DD784B` (npuls-oranje) | Fout; de tekst blijft `INK` |
| `LABEL_COLORS` | groen, oranje, `#B3261E` | Betrouwbaarheidslabels van het model |
| `ACTUAL` | `INK` | De werkelijke instroom in grafieken |
| `INK` / `MUTED` | bijna zwart / grijs | Tekst en toelichting |

**Merkregels**

- Blauw is waar je op klikt. Zwart is alleen voor tekst, nooit een vlak.
- Npuls gebruikt geen rood. De enige uitzondering is het label *Rood*: daar hoort de
  kleur bij de betekenis. Fouten zijn oranje.
- Kleur is nooit de enige drager van betekenis: een label heeft een stip én tekst
  (`style.pill_html`), en prognose en werkelijk verschillen ook in vorm.
- Tekst is minstens 12 px en heeft een contrast van minstens 4,5:1.

**Taal**: kort, met *je*, zonder vaktermen. Schrijf *marge* en niet *interval*,
*ernaast* en niet *WAPE*, *evenveel als vorig jaar* en niet *naïef*.

**Grafieken** maak je met ECharts (`ui.echart`); de opties staan als pure functies
in `gui/components/charts.py`. Houd het aantal reeksen, de rijvolgorde en de as
gelijk als alleen de week wijzigt, dan beweegt de grafiek mee. Namen in tooltips
komen uit gebruikersbestanden en gaan altijd door `esc`.

**CSS** zet je met `ui.add_css`: `ui.html` haalt `<style>` weg.

**Beweging** ondersteunt een verandering (week, voortgang) en staat uit bij
`prefers-reduced-motion`.

**Assets** (`gui/assets/`, geserveerd op `/gui-assets`): logo's, `illustraties/` van Npuls
en `fonts/`. Niets komt van een andere website, zodat de GUI ook zonder internet klopt.
De enige uitzondering is het formulier op de pagina Feedback, dat pas laadt als je die opent.
De licenties staan in `gui/assets/LICENTIES.md`.

- **Hiërarchie**: `states.section_title` (paginatitel) › `text-lg font-semibold`
  (sectie) › `text-base` (body) › `text-sm` in `MUTED` (toelichting).
- **Spacing**: 8px-grid via Quasar/Tailwind-classes (`gap-2`, `p-6`, …).
- **Iconen**: Font Awesome Free Solid. De code gebruikt de Material-naam en
  `components/icons.py` vertaalt die. Een icoon zonder vertaling laat een test falen; voeg
  het toe aan `ICONS` én aan het ingekorte lettertype. Npuls schrijft *Sharp Solid* voor,
  maar dat zit alleen in de betaalde versie.

## 3. De vijf UI-states

Elke pagina die werk uitvoert, kent expliciet deze states. Gebruik
`states.status_badge(state)` voor de badge.

| State | Badge | Visuele behandeling |
|-------|-------|---------------------|
| `idle` | grijs | Nog niet gestart; start-knop actief zodra invoer geldig is |
| `ready` | groen | Invoer compleet en geldig |
| `running` | blauw | Spinner, stop-knop zichtbaar, start-knop uitgeschakeld |
| `success` | groen | Groene bevestiging + navigatie naar de volgende stap |
| `failed` | oranje | `states.error_banner(...)` met herstelstap |

## 4. Leegsituaties

Elke pagina die data/config verwacht, toont bij leegte een
`states.empty_state(...)`: icoon + uitleg + één duidelijke call-to-action naar de
stap die het oplost. Nooit een kaal leeg scherm.

Voorbeeld (startpagina zonder project): "Nog geen project" → knop "Project
opzetten" → `/wizard`.

## 5. Foutafhandeling — actiegericht

Een gebruiker ziet **nooit** een kale traceback. Ruwe fouten gaan door
`errors.humanize_error(raw)`, dat een `FriendlyError(message, hint)` teruggeeft;
render die met `states.error_banner(message, hint)`.

| ❌ Niet tonen | ✅ Wel tonen |
|--------------|-------------|
| `FileNotFoundError: data/input/student_count_first-years.xlsx` | "Een benodigd bestand ontbreekt." + "Controleer de paden in Configuratie of draai eerst de ETL zonder --noetl." |

De volledige logregels blijven wél beschikbaar (uitklapbaar) voor wie ze wil zien.

## 6. Componentcontract (samengevat)

| Component | Functie | Bron |
|-----------|---------|------|
| Paginaschil | `page_shell(active, title)` | `components/layout.py` |
| Opmaak | `apply()`, `pill_html(label)` | `components/style.py` |
| Grafieken | `programmes`, `season`, `applicants`, `evidence` | `components/charts.py` |
| Statusbadge | `status_badge(state)` | `components/states.py` |
| Leegsituatie | `empty_state(icon, title, message, action_label, on_action)` | `components/states.py` |
| Foutbanner | `error_banner(message, hint)` | `components/states.py` |
| Infobanner | `info_banner(message)` | `components/states.py` |
| Sectiekop | `section_title(text, subtitle)` | `components/states.py` |
| Foutvertaling | `humanize_error(raw) -> FriendlyError` | `errors.py` |
| Rondleiding | `start(steps)` | `components/tour.py` |
| Lopende run | `register`, `busy`, `get` | `active_run.py` |
| Navigatiemodel | `WIZARD_FLOW`, `TOOLS`, `register_route`, `is_available` | `nav.py` |
