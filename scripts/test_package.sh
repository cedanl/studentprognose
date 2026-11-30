#!/usr/bin/env bash
# Smoke-test: bouwt de wheel en verifieert de gebruikersjournery end-to-end.
#
# Wat dit test:
#   1. Wheel bouwen en installeren slaagt
#   2. CLI is beschikbaar na installatie (--help)
#   3. `init` maakt de juiste mapstructuur aan (puur standalone)
#   4. Integratiepijplijn met repo-demodata — controleert dat de volledige
#      pipeline tot outputbestand loopt; data wordt gekopieerd vanuit de repo,
#      NIET meegeleverd in het wheel.
#   5. --noetl --yes combinatie — pipeline slaagt met al verwerkte data,
#      ETL en validatie worden overgeslagen
#   6. -sk (skipyears) vlag — pipeline slaagt met skip_years > 0
#   7. Exitcode 1 bij harde validatiefout — kapot telbestand triggert sys.exit(1)
#   8. Crash-injectie — STUDENTPROGNOSE_TEST_FORCE_WORKER_CRASH=1 forceert een
#      TerminatedWorkerError in de parallel-helper; de fallback uit PR #198 moet
#      kicken en de pipeline moet doorlopen tot outputbestand. Bewaakt issue #197
#      structureel, ook op Windows-runners.
#   9. Multi-instelling filter (#200) — --institution scoopt de teldata tot één
#      instelling (pipeline slaagt), en een onbekende instelling faalt hard
#      (exitcode != 0) i.p.v. stil een lege pipeline te draaien.
#  10. CWF-model (-d cwf, #308) — run met dashboard levert output met
#      Prognose_cwf, een consistent interval en geldige labels; -sk wordt
#      geweigerd.
#  11. CWF is de standaard (#332) — een run zonder -d levert CWF-output en meldt
#      dat; zonder oktoberbestand faalt de standaard-run hard met een hint naar
#      -d i, en -d i levert op die data wél prognoses.
#
# Stappen 4, 5 en 8 draaien expliciet -d b (beide sporen): ze bewaken de
# ensemble-pijplijn, de audittrail en de worker-fallback, niet de default.
#
# Gebruik: bash scripts/test_package.sh [--skip-build]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKIP_BUILD="${1:-}"

echo "=== [1] Build en installeer ==="
if [ "$SKIP_BUILD" = "--skip-build" ]; then
    WHEEL="$(ls "$REPO_ROOT/dist"/*.whl 2>/dev/null | sort -V | tail -1)"
    [ -z "$WHEEL" ] && echo "Geen wheel in dist/ — verwijder --skip-build" && exit 1
else
    cd "$REPO_ROOT" && uv build --out-dir "$REPO_ROOT/dist" -q
    WHEEL="$(ls "$REPO_ROOT/dist"/*.whl | sort -V | tail -1)"
fi
echo "Wheel: $(basename "$WHEEL")"

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT
cd "$WORK_DIR"
uv init --no-readme -q && uv add "$WHEEL" -q
echo "OK"

echo ""
echo "=== [2] --help werkt ==="
uv run studentprognose --help > /dev/null
echo "OK"

echo ""
echo "=== [3] init maakt structuur aan ==="
uv run studentprognose init > /dev/null
[ -f configuration/configuration.json ]   || { echo "FOUT: configuration.json ontbreekt"; exit 1; }
[ -f configuration/filtering/base.json ]  || { echo "FOUT: filtering/base.json ontbreekt"; exit 1; }
[ -d data/input_raw/telbestanden ]        || { echo "FOUT: data/input_raw/telbestanden ontbreekt"; exit 1; }
[ -d data/output ]                        || { echo "FOUT: data/output ontbreekt"; exit 1; }
# Audittrail mag NIET als lege placeholder bestaan: hij ontstaat lui bij eerste run.
[ ! -f data/output/_totaal_first-years_beide.xlsx ] || { echo "FOUT: _totaal_*.xlsx bestaat al na init"; exit 1; }
echo "OK"

echo ""
echo "=== [4] Integratiepijplijn met repo-demodata ==="
cp -r "$REPO_ROOT/data/input_raw/telbestanden"           data/input_raw/
cp    "$REPO_ROOT/data/input_raw/individuele_aanmelddata.csv" data/input_raw/
cp    "$REPO_ROOT/data/input_raw/oktober_bestand.xlsx"   data/input_raw/
uv run studentprognose -w 6 -y 2020 -d b --yes > /dev/null
[ -f data/output/output_first-years_beide.xlsx ] || { echo "FOUT: output ontbreekt"; exit 1; }
[ -f data/output/_totaal_first-years_beide.xlsx ] || { echo "FOUT: _totaal_*.xlsx ontbreekt na eerste run"; exit 1; }
ROWS_AFTER_RUN1=$(uv run python -c "import pandas as pd; print(len(pd.read_excel('data/output/_totaal_first-years_beide.xlsx')))")
echo "OK (_totaal_first-years_beide.xlsx: $ROWS_AFTER_RUN1 rijen)"

echo ""
echo "=== [5] --noetl --yes combinatie ==="
# Stap 4 heeft de verwerkte inputbestanden al aangemaakt in data/input/.
# --noetl slaat ETL en validatie over; de pipeline moet slagen op de bestaande data.
uv run studentprognose -w 6 -y 2020 -d b --noetl --yes > /dev/null
[ -f data/output/output_first-years_beide.xlsx ] || { echo "FOUT: output ontbreekt na --noetl run"; exit 1; }
# Identieke run mag de audittrail NIET dupliceren — idempotentie per (jaar, week).
ROWS_AFTER_RUN2=$(uv run python -c "import pandas as pd; print(len(pd.read_excel('data/output/_totaal_first-years_beide.xlsx')))")
[ "$ROWS_AFTER_RUN1" = "$ROWS_AFTER_RUN2" ] || { echo "FOUT: audittrail-dupliceerde rijen ($ROWS_AFTER_RUN1 → $ROWS_AFTER_RUN2)"; exit 1; }
echo "OK"

echo ""
echo "=== [6] -sk (skipyears) vlag ==="
# Bewaakt regressie op issue #109: Skip_prediction KeyError bij skip_years > 0.
uv run studentprognose -w 6 -y 2022 -d cumulative -sk 1 --noetl --yes > /dev/null
[ -f data/output/output_prelim_cumulatief.xlsx ] || { echo "FOUT: output ontbreekt na -sk run"; exit 1; }
echo "OK"

echo ""
echo "=== [7] Exitcode 1 bij harde validatiefout ==="
# Maak een kapot telbestand aan zonder de vereiste kolommen.
# De validatie moet een hard error geven en afsluiten met exitcode 1.
BROKEN_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR" "$BROKEN_DIR"' EXIT
mkdir -p "$BROKEN_DIR/data/input_raw/telbestanden"
echo "col1;col2" > "$BROKEN_DIR/data/input_raw/telbestanden/telbestandY2024W10.csv"
echo "a;b"       >> "$BROKEN_DIR/data/input_raw/telbestanden/telbestandY2024W10.csv"
if (cd "$BROKEN_DIR" && uv run --with "$WHEEL" studentprognose -w 10 -y 2024 --yes 2>/dev/null); then
    echo "FOUT: exitcode 0 verwacht bij harde validatiefout, maar pipeline slaagde"
    exit 1
fi
echo "OK"

echo ""
echo "=== [8] Crash-injectie: fallback fires bij geforceerde worker-crash ==="
# Bewaakt issue #197/PR #198 structureel: STUDENTPROGNOSE_TEST_FORCE_WORKER_CRASH=1
# forceert een TerminatedWorkerError op de eerste joblib-poging in de SARIMA-stap.
# De fallback (n_jobs=2) moet kicken, de fallback-waarschuwing moet zichtbaar zijn
# in stdout, en de pipeline moet doorlopen tot een outputbestand.
#
# We zetten 'runtime.cpu_count' expliciet op 4 zodat n_jobs > FALLBACK_N_JOBS (=2),
# anders re-raised de helper de geforceerde crash (overeenkomstig echt OOM-gedrag).
uv run python - <<'PYEOF'
import json, pathlib
p = pathlib.Path("configuration/configuration.json")
c = json.loads(p.read_text(encoding="utf-8"))
c.setdefault("runtime", {})["cpu_count"] = 4
p.write_text(json.dumps(c, indent=2), encoding="utf-8")
PYEOF

CRASH_LOG="$WORK_DIR/crash-injection.log"
# Verwijder de output van eerdere stappen zodat de aanwezigheid-check
# bewijst dat deze run zelf schreef.
rm -f data/output/output_first-years_beide.xlsx
if ! STUDENTPROGNOSE_TEST_FORCE_WORKER_CRASH=1 \
        uv run studentprognose -w 6 -y 2020 -d b --noetl --yes > "$CRASH_LOG" 2>&1; then
    echo "FOUT: pipeline crashte bij geforceerde worker-crash — fallback fired niet"
    tail -n 30 "$CRASH_LOG"
    exit 1
fi
[ -f data/output/output_first-years_beide.xlsx ] \
    || { echo "FOUT: output ontbreekt na crash-injectie run"; exit 1; }
grep -q "Opnieuw proberen met n_jobs=2" "$CRASH_LOG" \
    || { echo "FOUT: fallback-waarschuwing niet gevonden in log — fallback fired niet"; tail -n 30 "$CRASH_LOG"; exit 1; }
echo "OK"

echo ""
echo "=== [9] Multi-instelling filter (--institution) ==="
# De demo-teldata bevat 52 instellingen (Brincodes). --institution 21PC moet de
# pipeline tot die ene instelling scopen en gewoon een outputbestand opleveren.
# Verwijder eerst een eventueel achtergebleven outputbestand (van een vorige
# lokale run of eerdere stap), zodat de -f check hieronder écht bewijst dat déze
# run output produceerde en niet stilletjes slaagt op een oud bestand.
rm -f data/output/output_prelim_cumulatief.xlsx
FILTER_LOG="$(uv run studentprognose -w 6 -y 2024 -d cumulative --noetl --yes --institution 21PC)"
[ -f data/output/output_prelim_cumulatief.xlsx ] || { echo "FOUT: output ontbreekt na --institution run"; exit 1; }
# De run moet de gebruiker informeren waarvoor er gerekend wordt.
# Here-string i.p.v. `echo | grep -q`: met pipefail geeft een vroeg stoppende
# grep -q een SIGPIPE aan echo zodra de log groter is dan de pipe-buffer.
grep -q "Instellingsfilter actief: 21PC" <<< "$FILTER_LOG" \
    || { echo "FOUT: scope-melding voor actief filter niet gevonden"; echo "$FILTER_LOG" | tail -n 20; exit 1; }
# Zonder filter moet de tool expliciet melden dat álle instellingen meedraaien.
NOFILTER_LOG="$(uv run studentprognose -w 6 -y 2024 -d cumulative --noetl --yes)"
grep -q "Instellingsfilter: geen — alle" <<< "$NOFILTER_LOG" \
    || { echo "FOUT: scope-melding voor 'geen filter' niet gevonden"; echo "$NOFILTER_LOG" | tail -n 20; exit 1; }
# Een onbekende instelling mag NIET stil een lege pipeline draaien: harde fout.
if uv run studentprognose -w 6 -y 2024 -d cumulative --noetl --yes --institution ZZZZ 2>/dev/null; then
    echo "FOUT: exitcode 0 verwacht bij onbekende instelling, maar pipeline slaagde"
    exit 1
fi
echo "OK"

echo ""
echo "=== [10] CWF-model (-d cwf) ==="
rm -f data/output/output_first-years_cwf.xlsx
uv run studentprognose -w 6 -y 2024 -d cwf --noetl --yes --dashboard > /dev/null
[ -f data/output/output_first-years_cwf.xlsx ] || { echo "FOUT: CWF-output ontbreekt"; exit 1; }
[ -f data/output/visualisations/cwf/dashboard.html ] || { echo "FOUT: CWF-dashboard ontbreekt"; exit 1; }
uv run python - <<'PYEOF'
import pandas as pd
d = pd.read_excel("data/output/output_first-years_cwf.xlsx")
rows = d[(d["Collegejaar"] == 2024) & (d["Weeknummer"] == 6) & d["Prognose_cwf"].notna()]
assert not rows.empty, "geen CWF-voorspellingen in de voorspelweek"
assert (rows["cwf_ondergrens"] <= rows["Prognose_cwf"]).all(), "ondergrens boven prognose"
assert (rows["Prognose_cwf"] <= rows["cwf_bovengrens"]).all(), "bovengrens onder prognose"
assert rows["cwf_betrouwbaarheid"].isin(["Groen", "Oranje", "Rood"]).all(), "onbekend label"
assert "MAE_Prognose_cwf" in d.columns, "foutkolom ontbreekt"
print(f"  {len(rows)} CWF-prognoses gecontroleerd")
PYEOF
if uv run studentprognose -w 6 -y 2024 -d cwf -sk 1 --noetl --yes > /dev/null 2>&1; then
    echo "FOUT: -d cwf -sk 1 moet falen"
    exit 1
fi
echo "OK"

echo ""
echo "=== [11] CWF is de standaard (zonder -d) ==="
rm -f data/output/output_first-years_cwf.xlsx
DEFAULT_LOG="$(uv run studentprognose -w 6 -y 2024 --noetl --yes)"
[ -f data/output/output_first-years_cwf.xlsx ] || { echo "FOUT: run zonder -d leverde geen CWF-output"; exit 1; }
grep -q "Model: CWF (standaard" <<< "$DEFAULT_LOG" \
    || { echo "FOUT: melding over het standaardmodel ontbreekt"; echo "$DEFAULT_LOG" | tail -n 20; exit 1; }
# Zonder oktoberbestand: standaard-run faalt hard (exit 1) mét hint naar -d i ...
# `uv run --project "$WORK_DIR"` gebruikt de omgeving uit stap 1 (met de zojuist
# gebouwde wheel); `uv run --with "$WHEEL"` kan bij een ongewijzigd versienummer
# een eerder gecachte build van dezelfde wheel-naam pakken.
NOOKT_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR" "$BROKEN_DIR" "$NOOKT_DIR"' EXIT
mkdir -p "$NOOKT_DIR/data/input_raw" "$NOOKT_DIR/configuration"
cp -r "$REPO_ROOT/data/input_raw/telbestanden" "$NOOKT_DIR/data/input_raw/"
cp    "$REPO_ROOT/data/input_raw/individuele_aanmelddata.csv" "$NOOKT_DIR/data/input_raw/"
cp configuration/configuration.json "$NOOKT_DIR/configuration/"
set +e
NOOKT_LOG="$(cd "$NOOKT_DIR" && uv run --project "$WORK_DIR" studentprognose -w 6 -y 2024 --yes 2>&1)"
NOOKT_RC=$?
set -e
[ "$NOOKT_RC" = "1" ] || { echo "FOUT: exitcode 1 verwacht zonder oktoberbestand, kreeg $NOOKT_RC"; echo "$NOOKT_LOG" | tail -n 20; exit 1; }
grep -q "Oktoberbestand niet gevonden" <<< "$NOOKT_LOG" \
    || { echo "FOUT: melding over ontbrekend oktoberbestand ontbreekt"; echo "$NOOKT_LOG" | tail -n 20; exit 1; }
grep -q -- "-d i" <<< "$NOOKT_LOG" \
    || { echo "FOUT: hint naar -d i ontbreekt"; echo "$NOOKT_LOG" | tail -n 20; exit 1; }
# ... en het individuele spoor (leert van de inschrijfstatus, niet van de
# oktobertelling) levert op dezelfde data wél prognoses.
(cd "$NOOKT_DIR" && uv run --project "$WORK_DIR" studentprognose -w 6 -y 2024 -d i --yes > /dev/null 2>&1) \
    || { echo "FOUT: -d i faalt zonder oktoberbestand"; exit 1; }
(cd "$NOOKT_DIR" && uv run --project "$WORK_DIR" python - <<'PYEOF'
import pandas as pd
d = pd.read_excel("data/output/output_first-years_individueel.xlsx")
rows = d[(d["Collegejaar"] == 2024) & (d["Weeknummer"] == 6) & d["SARIMA_individual"].notna()]
assert not rows.empty, "-d i zonder oktobertelling leverde geen prognoses"
print(f"  -d i zonder oktobertelling: {len(rows)} prognoses")
PYEOF
)
echo "OK"

echo ""
echo "=== Klaar ==="
