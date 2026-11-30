import pandas as pd
import os
from studentprognose.utils.weeks import DataOption
from studentprognose.utils.programme_key import normalize_programme_series
from studentprognose.data.programme_names import (
    fill_programme_names,
    load_programme_names,
    warn_missing_programme_names,
)
from studentprognose.data.preprocessing.add_zero_weeks import AddWeeksWherePreapplicantsAreZero
from studentprognose.data.preprocessing.institution_filter import apply_institution_filter


def _normalize_programme_code(df, column):
    """Normaliseer de programmesleutel naar één canoniek dtype, in place.

    Sinds de isatcode-migratie is de programmesleutel een (numerieke) CROHO-code.
    Die moet als ééN dtype door de hele pipeline lopen, anders falen de merges en
    de CI-subset-``isin`` op gemengde types. Numerieke sleutels worden ``Int64``
    (NaN-veilig, geen float-``.0``-staart); voor het legacy-formaat (leesbare
    namen) blijft het string. No-op als de kolom ontbreekt. Zie
    :mod:`studentprognose.utils.programme_key`.
    """
    if df is None or column not in df.columns:
        return
    df[column] = normalize_programme_series(df[column])


def _merge_new_cumulative_data(data_cumulative, src_path, dst_path):
    """Merge a new cumulative CSV into the canonical cumulative dataset.

    Writes the merged result to dst_path and removes src_path. The caller is
    responsible for checking that src_path exists before calling this function.

    Note: crash-safety (atomic write / backup) is not implemented here.
    See issue #78 for context.
    """
    print(f"Merging {src_path} into {dst_path} and removing source file...")

    data_cumulative_new = pd.read_csv(src_path, sep=";", skiprows=[1])

    years = data_cumulative_new["Collegejaar"].unique()
    weeks = data_cumulative_new["Weeknummer"].unique()

    data_cumulative = pd.concat([data_cumulative, data_cumulative_new], ignore_index=True)
    data_cumulative = data_cumulative.drop_duplicates(
        subset=[
            "Collegejaar",
            "Weeknummer",
            "Groepeernaam Croho",
            "Type hoger onderwijs",
            "Herinschrijving",
            "Hogerejaars",
            "Herkomst",
        ],
        keep="last",
    )

    add_weeks_where_preapplicants_are_zero = AddWeeksWherePreapplicantsAreZero(
        data_cumulative, years, weeks
    )
    add_weeks_where_preapplicants_are_zero.add_weeks()
    data_cumulative = add_weeks_where_preapplicants_are_zero.data_cumulative

    data_cumulative.to_csv(dst_path, sep=";", index=False)
    os.remove(src_path)

    return data_cumulative


def filter_datasets_by_institution(datasets, configuration):
    """Scoop de geladen datasets tot de instelling(en) uit ``institution_filter``.

    Toegepast op de sporen die een instellingskolom dragen (het cumulatieve spoor
    uit de landelijke teldata). Het individuele spoor (eigen aanmeldexport, geen
    Brincode-kolom) en het label ``student_count`` worden ongemoeid gelaten:
    :func:`apply_institution_filter` is een no-op wanneer de kolom ontbreekt.

    Een lege ``institution_filter`` (default) laat alle datasets ongewijzigd —
    dan behoudt de pipeline alle instellingen (backwards compatible).

    Args:
        datasets: De 5-tuple uit :func:`load_data`
            ``(individual, cumulative, student_numbers, latest, ensemble)``.
        configuration: De configuratiedict.

    Print altijd één regel met de instellings-scope van de run (issue #200), of
    er nu wél of níét gefilterd wordt, zodat de eindgebruiker nooit ongemerkt
    over alle instellingen (of over de verkeerde) rekent.

    Returns:
        De (mogelijk) gefilterde 5-tuple, in dezelfde volgorde.
    """
    institutions = configuration.get("institution_filter", [])
    institution_col = configuration.get("column_roles", {}).get(
        "institution", "Korte naam instelling"
    )

    data_individual, data_cumulative, *rest = datasets

    # Rapporteer de scope op basis van het cumulatieve spoor: het enige spoor dat
    # de instellingsdimensie (Brincode) draagt. Gebeurt vóór het filteren, zodat
    # de melding "X van Y rijen" het totaal vóór filtering laat zien.
    _report_institution_scope(data_cumulative, institutions, institution_col)

    if not institutions:
        return datasets

    data_individual = apply_institution_filter(data_individual, institutions, institution_col)
    data_cumulative = apply_institution_filter(data_cumulative, institutions, institution_col)
    return (data_individual, data_cumulative, *rest)


def _format_nl_int(n: int) -> str:
    """Formatteer een geheel getal met een Nederlandse duizendtalscheiding (``.``)."""
    return f"{n:,}".replace(",", ".")


def _report_institution_scope(reference_df, institutions, institution_col) -> None:
    """Print één regel die samenvat waarvoor deze run rekent.

    De eindgebruiker moet altijd weten of er gefilterd wordt (en op welke
    instelling(en)) of niet (alle instellingen). De telling is gebaseerd op
    ``reference_df`` — het cumulatieve spoor, het enige spoor met een
    instellingskolom.

    Args:
        reference_df: Het cumulatieve DataFrame (of ``None`` als dat spoor niet
            geladen is), gebruikt om het totaal en de beschikbare instellingen
            te tellen.
        institutions: De actieve filterlijst (leeg = geen filter).
        institution_col: Naam van de instellingskolom.
    """
    has_column = reference_df is not None and institution_col in reference_df.columns

    if not has_column:
        # Geen spoor met instellingsdimensie geladen (bijv. individueel-only run).
        # Alleen melden als de gebruiker tóch een filter zette dat hier niet
        # toegepast kan worden — anders zou de regel ruis zijn.
        if institutions:
            gevraagd = ", ".join(str(i) for i in institutions)
            print(
                f"Instellingsfilter: '{gevraagd}' opgegeven, maar er is geen spoor met "
                f"een instellingskolom ('{institution_col}') geladen — filter niet toegepast."
            )
        return

    col_as_str = reference_df[institution_col].astype(str)
    total_rows = len(col_as_str)
    available = col_as_str.nunique()

    if not institutions:
        print(
            f"Instellingsfilter: geen — alle {available} instellingen worden meegenomen "
            f"({_format_nl_int(total_rows)} rijen). "
            "Zet 'institution_filter' (of --institution) om je eigen instelling(en) te kiezen."
        )
        return

    wanted = [str(i) for i in institutions]
    kept_rows = int(col_as_str.isin(wanted).sum())
    print(
        f"Instellingsfilter actief: {', '.join(wanted)} — {_format_nl_int(kept_rows)} van "
        f"{_format_nl_int(total_rows)} rijen behouden (uit {available} beschikbare instellingen)."
    )


def get_path_latest(paths, data_option):
    if data_option == DataOption.INDIVIDUAL:
        return paths.get("path_latest_individual", "")
    elif data_option == DataOption.CUMULATIVE:
        return paths.get("path_latest_cumulative", "")
    elif data_option == DataOption.CWF:
        return paths.get("path_latest_cwf", "")
    return ""


def load_data(configuration, data_option):
    paths = configuration["paths"]

    data_individual = None
    if data_option == DataOption.INDIVIDUAL or data_option == DataOption.BOTH_DATASETS:
        data_individual = (
            pd.read_csv(paths["path_individual"], sep=";", skiprows=[1])
            if (paths["path_individual"] != "" and os.path.exists(paths["path_individual"]))
            else None
        )

    data_cumulative = None
    if data_option in (DataOption.CUMULATIVE, DataOption.BOTH_DATASETS, DataOption.CWF):
        data_cumulative = (
            pd.read_csv(paths["path_cumulative"], sep=";", skiprows=[1], low_memory=True)
            if (paths["path_cumulative"] != "" and os.path.exists(paths["path_cumulative"]))
            else None
        )
        if os.path.exists(paths["path_cumulative_new"]):
            data_cumulative = _merge_new_cumulative_data(
                data_cumulative, paths["path_cumulative_new"], paths["path_cumulative"]
            )

    path_latest = get_path_latest(paths, data_option)
    data_latest = (
        pd.read_excel(path_latest)
        if (path_latest != "" and os.path.exists(path_latest))
        else None
    )

    data_weighted_ensemble = (
        pd.read_excel(paths["path_ensemble_weights"])
        if (
            paths["path_ensemble_weights"] != "" and os.path.exists(paths["path_ensemble_weights"])
        )
        else None
    )

    # Ontbreekt het bestand (geen oktobertelling aangeleverd), dan None i.p.v. een
    # FileNotFoundError: zo kan -d cwf een duidelijke melding geven en draait
    # -d c zonder studentaantallen door, net als bij de andere optionele bestanden.
    path_student_count = paths["path_student_count_first-years"]
    data_student_numbers_first_years = (
        pd.read_excel(path_student_count)
        if path_student_count != "" and os.path.exists(path_student_count)
        else None
    )

    # Normaliseer de programmesleutel (CROHO-code) in het label. Sinds de
    # isatcode-migratie is de sleutel numeriek (-> Int64); hij moet als ééN dtype
    # door de pipeline lopen, anders falen de student_count-merges en de
    # CI-subset-isin op gemengde types. Voor legacy (leesbare namen) = no-op.
    _roles = configuration.get("column_roles", {})
    _normalize_programme_code(data_student_numbers_first_years, _roles.get("programme"))
    # De ensemble-gewichten dragen de programmesleutel in de kolom "Programme";
    # normaliseer mee zodat de merge in de postprocessor op gelijk dtype joint.
    _normalize_programme_code(data_weighted_ensemble, "Programme")

    if data_individual is not None:
        columns_i = configuration["columns"]["individual"]
        data_individual = data_individual.rename(
            columns={
                columns_i["Sleutel"]: "Sleutel",
                columns_i["Datum Verzoek Inschr"]: "Datum Verzoek Inschr",
                columns_i["Ingangsdatum"]: "Ingangsdatum",
                columns_i["Collegejaar"]: "Collegejaar",
                columns_i["Datum intrekking vooraanmelding"]: "Datum intrekking vooraanmelding",
                columns_i["Inschrijfstatus"]: "Inschrijfstatus",
                columns_i["Faculteit"]: "Faculteit",
                columns_i["Examentype"]: "Examentype",
                columns_i["Croho"]: "Croho",
                columns_i["Croho groepeernaam"]: "Croho groepeernaam",
                columns_i["Opleiding"]: "Opleiding",
                columns_i["Hoofdopleiding"]: "Hoofdopleiding",
                columns_i["Eerstejaars croho jaar"]: "Eerstejaars croho jaar",
                columns_i["Is eerstejaars croho opleiding"]: "Is eerstejaars croho opleiding",
                columns_i["Is hogerejaars"]: "Is hogerejaars",
                columns_i["BBC ontvangen"]: "BBC ontvangen",
                columns_i["Type vooropleiding"]: "Type vooropleiding",
                columns_i["Nationaliteit"]: "Nationaliteit",
                columns_i["EER"]: "EER",
                columns_i["Geslacht"]: "Geslacht",
                columns_i["Geverifieerd adres postcode"]: "Geverifieerd adres postcode",
                columns_i["Geverifieerd adres plaats"]: "Geverifieerd adres plaats",
                columns_i["Geverifieerd adres land"]: "Geverifieerd adres land",
                columns_i["Studieadres postcode"]: "Studieadres postcode",
                columns_i["Studieadres land"]: "Studieadres land",
                columns_i["School code eerste vooropleiding"]: "School code eerste vooropleiding",
                columns_i["School eerste vooropleiding"]: "School eerste vooropleiding",
                columns_i["Plaats code eerste vooropleiding"]: "Plaats code eerste vooropleiding",
                columns_i["Land code eerste vooropleiding"]: "Land code eerste vooropleiding",
                columns_i["Aantal studenten"]: "Aantal studenten",
            }
        )

    if data_cumulative is not None:
        columns_c = configuration["columns"]["cumulative"]
        data_cumulative = data_cumulative.rename(
            columns={
                columns_c["Korte naam instelling"]: "Korte naam instelling",
                columns_c["Collegejaar"]: "Collegejaar",
                columns_c["Weeknummer rapportage"]: "Weeknummer rapportage",
                columns_c["Weeknummer"]: "Weeknummer",
                columns_c["Faculteit"]: "Faculteit",
                columns_c["Type hoger onderwijs"]: "Type hoger onderwijs",
                columns_c["Groepeernaam Croho"]: "Groepeernaam Croho",
                columns_c["Naam Croho opleiding Nederlands"]: "Naam Croho opleiding Nederlands",
                columns_c["Croho"]: "Croho",
                columns_c["Herinschrijving"]: "Herinschrijving",
                columns_c["Hogerejaars"]: "Hogerejaars",
                columns_c["Herkomst"]: "Herkomst",
                columns_c["Gewogen vooraanmelders"]: "Gewogen vooraanmelders",
                columns_c["Ongewogen vooraanmelders"]: "Ongewogen vooraanmelders",
                columns_c[
                    "Aantal aanmelders met 1 aanmelding"
                ]: "Aantal aanmelders met 1 aanmelding",
                columns_c["Inschrijvingen"]: "Inschrijvingen",
            }
        )

        # Zelfde normalisatie als bij het label: de cumulatieve programmesleutel
        # (croho_source) moet hetzelfde dtype (Int64 voor isatcodes) hebben vóór de
        # CI-subset (die selected_set hieruit bouwt) en vóór de strategie-merges
        # met student_count.
        _normalize_programme_code(data_cumulative, _roles.get("croho_source"))

        # Officiële opleidingsnaam (DUO) invullen waar de bron alleen de code
        # levert (#326). Alleen een etiket: de code blijft de sleutel.
        names = load_programme_names(paths.get("path_programme_names", ""))
        missing = fill_programme_names(
            data_cumulative, "Croho", "Naam Croho opleiding Nederlands", names
        )
        warn_missing_programme_names(missing)

    return (
        data_individual,
        data_cumulative,
        data_student_numbers_first_years,
        data_latest,
        data_weighted_ensemble,
    )
