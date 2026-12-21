"""Lezen, valideren en schrijven van ``configuration.json``.

Pure logica (geen NiceGUI) zodat de validatie getest kan worden. De editor-UI
(:mod:`gui.pages.config_page`) bouwt hierop.
"""

from __future__ import annotations

import json
import os

from gui import hosting
from studentprognose.config import cwf_params_errors, load_defaults
from studentprognose.models import (
    CLASSIFIER_REGISTRY,
    FORECASTER_REGISTRY,
    REGRESSOR_REGISTRY,
)

#: Keuzelijsten voor de modelkeuzes. Afgeleid uit de model-registries in de
#: package (single source of truth): voeg je daar een model toe, dan verschijnt
#: het automatisch in de GUI-dropdowns — geen tweede lijst om te onderhouden.
TIMESERIES_CHOICES = list(FORECASTER_REGISTRY)
REGRESSOR_CHOICES = list(REGRESSOR_REGISTRY)
CLASSIFIER_CHOICES = list(CLASSIFIER_REGISTRY)

#: De ensemble-gewichtgroepen uit de gebundelde default-configuratie (single
#: source of truth). Dient als fallback zodat de editor de verwachte groepen
#: toont wanneer een config ze nog niet bevat.
ENSEMBLE_GROUPS = list(load_defaults().get("ensemble_weights", {}))

#: Tolerantie waarbinnen een gewichtsgroep als "telt op tot 1.0" geldt.
_WEIGHT_TOLERANCE = 1e-6


def load_config(path: str) -> dict:
    """Laad een configuratie-JSON.

    Raises:
        FileNotFoundError: Als het bestand niet bestaat.
        json.JSONDecodeError: Als het geen geldige JSON is.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_config(path: str, config: dict) -> None:
    """Schrijf de configuratie als nette, ingesprongen JSON (UTF-8, 4 spaties).

    Raises:
        PermissionError: In hostmodus (#350), als een pad buiten het project
            wijst. Zo kan een configuratie ook niet tijdens het starten van een
            run nog naar bestanden van de server of van anderen gaan verwijzen.
    """
    if hosting.is_hosted():
        project = os.path.dirname(os.path.dirname(os.path.abspath(path)))
        outside = hosting.config_paths_outside(config, project)
        if outside:
            raise PermissionError(
                "deze paden liggen buiten je project: " + "; ".join(outside)
            )
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=4)
        f.write("\n")


def validate_ensemble_weights(ensemble_weights: dict) -> list[str]:
    """Controleer dat elke gewichtsgroep optelt tot 1.0.

    Args:
        ensemble_weights: De ``ensemble_weights``-dict uit de configuratie.

    Returns:
        Een lijst met foutmeldingen (leeg = geldig). Elke groep met een som die
        niet (binnen tolerantie) 1.0 is levert één melding op.
    """
    errors: list[str] = []
    for group, weights in ensemble_weights.items():
        if not isinstance(weights, dict):
            errors.append(f"Groep '{group}' heeft geen geldige gewichten.")
            continue
        individual = weights.get("individual")
        cumulative = weights.get("cumulative")
        if individual is None or cumulative is None:
            errors.append(f"Groep '{group}' mist 'individual' of 'cumulative'.")
            continue
        total = individual + cumulative
        if abs(total - 1.0) > _WEIGHT_TOLERANCE:
            errors.append(
                f"Groep '{group}': individual + cumulative = {total:g} (moet 1.0 zijn)."
            )
    return errors


def validate_config(config: dict) -> list[str]:
    """Voer alle validaties uit en geef een gecombineerde lijst met fouten terug."""
    errors: list[str] = []
    errors.extend(validate_ensemble_weights(config.get("ensemble_weights", {})))
    cwf_params = config.get("model_config", {}).get("cwf_params")
    if cwf_params is not None:
        errors.extend(cwf_params_errors(cwf_params))
    return errors


def excluded_years(excluded_data_points: list[dict]) -> list[int]:
    """Geef de gesorteerde, unieke jaren terug die in uitsluitingsregels voorkomen.

    Een regel telt mee zodra hij een ``year`` bevat, ook als hij daarnaast op
    herkomst/examentype/opleiding filtert (partiële uitsluiting binnen dat
    jaar) — zelfde groepering als de jaar-chips in de configuratie-editor.
    """
    years = {row["year"] for row in excluded_data_points if row.get("year") is not None}
    return sorted(years)


def parse_json(text: str) -> dict:
    """Parse een JSON-string naar een dict.

    Raises:
        json.JSONDecodeError: Bij ongeldige JSON.
        ValueError: Als de top-level geen object is.
    """
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("De configuratie moet een JSON-object zijn.")
    return parsed
