"""Feedback uit de GUI bewaren (gehost) of klaarzetten als mail (lokaal).

Gehost komt een ingevulde vragenlijst als één regel JSON in ``feedback.jsonl`` in de
datamap. De regel bevat bewust geen gebruikersnaam of werkruimte. Pure logica.
"""

from __future__ import annotations

import datetime
import json
import os
import threading
import urllib.parse

#: Ontvanger van feedback per mail.
FEEDBACK_ADDRESS = "ceda@surf.nl"

FEEDBACK_FILE = "feedback.jsonl"

#: Langere tekst wordt afgekapt, zodat niemand de schijf vol kan zetten.
MAX_TEXT = 4000

#: Boven deze grootte (bytes) neemt de server geen feedback meer aan.
MAX_FILE_BYTES = 5 * 1024 * 1024

#: Vragen met vaste antwoorden: sleutel → (vraag, antwoorden).
QUESTIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    "gemak": ("Hoe makkelijk vond je het?", ("Lastig", "Gaat wel", "Makkelijk")),
    "gebruik": ("Zou je dit bij jouw instelling willen gebruiken?", ("Nee", "Misschien", "Ja")),
}

_LOCK = threading.Lock()


def as_text(answers: dict[str, str | None], text: str) -> str:
    """De ingevulde vragenlijst als leesbare tekst, voor in een mail."""
    lines = [f"{QUESTIONS[key][0]} {value}" for key, value in answers.items() if value]
    return "\n".join([*lines, text.strip()]).strip()


def feedback_mailto(text: str) -> str:
    """Bouw een ``mailto:``-link met de feedback als berichttekst.

    Args:
        text: De door de gebruiker ingevoerde feedback.

    Returns:
        Een URL-gecodeerde ``mailto:``-link.
    """
    query = urllib.parse.urlencode(
        {"subject": "Feedback Studentprognose-GUI", "body": text.strip()},
        quote_via=urllib.parse.quote,
    )
    return f"mailto:{FEEDBACK_ADDRESS}?{query}"


def store(data_dir: str, answers: dict[str, str | None], text: str, page: str) -> None:
    """Bewaar één ingevulde vragenlijst, zonder gegevens over de invuller.

    Args:
        data_dir: Datamap van de hostmodus.
        answers: Antwoord per sleutel uit :data:`QUESTIONS`.
        text: Vrije tekst.
        page: Pagina waarop de vragenlijst is ingevuld.

    Raises:
        OSError: Als de feedback niet op te slaan is.
    """
    path = os.path.join(data_dir, FEEDBACK_FILE)
    record = {
        "datum": datetime.date.today().isoformat(),
        "pagina": page,
        **{key: answers.get(key) for key in QUESTIONS},
        "tekst": text.strip()[:MAX_TEXT],
    }
    with _LOCK:
        if os.path.exists(path) and os.path.getsize(path) > MAX_FILE_BYTES:
            raise OSError("het feedbackbestand is vol")
        with open(path, "a", encoding="utf-8") as out:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
