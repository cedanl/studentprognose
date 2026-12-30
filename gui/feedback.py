"""Link naar het feedbackformulier (#360).

De GUI bewaart zelf geen feedback: de pagina Feedback toont een extern formulier. Alleen
de beheerder van dat formulier ziet de antwoorden. Pure logica, zonder NiceGUI.
"""

from __future__ import annotations

import urllib.parse

#: Formulier van CEDA. Staat in elke geïnstalleerde versie: pas het formulier aan in
#: plaats van het te vervangen, anders werkt de knop in oudere versies niet meer.
DEFAULT_FORM_URL = (
    "https://forms.cloud.microsoft/Pages/ResponsePage.aspx"
    "?id=n0rQihAaCEiUgLii-KDaFPq5hAmzkgJOkWSg6D_Xu6pUMTNMVVJKRFZVSUVCTEVJVTY0UlJaT05ZQi4u"
)

#: Waarde waarmee een beheerder de feedbackpagina uitzet.
OFF = "off"

_MICROSOFT_HOSTS = ("forms.cloud.microsoft", "forms.office.com", "forms.microsoft.com")
_GOOGLE_HOST = "docs.google.com"


def parse_form_url(raw: str | None) -> str | None:
    """Bepaal welk formulier de GUI toont.

    Args:
        raw: Ingestelde waarde; leeg betekent het standaardformulier.

    Returns:
        De link voor invullers, of ``None`` als feedback uitstaat.

    Raises:
        ValueError: Als de waarde geen https-link is, of de link is waarmee je het
            formulier bewerkt.
    """
    value = (raw or "").strip()
    if not value:
        return DEFAULT_FORM_URL
    if value.lower() == OFF:
        return None
    try:
        parts = urllib.parse.urlsplit(value)
        host = parts.hostname
    except ValueError:
        host = None
    if not host or parts.scheme != "https" or any(c.isspace() for c in value):
        raise ValueError(f"moet een https-link of '{OFF}' zijn, niet {value!r}.")
    path = parts.path.lower()
    if (host in _MICROSOFT_HOSTS and "/designpage" in path) or (
        host == _GOOGLE_HOST and path.endswith("/edit")
    ):
        raise ValueError(
            "is de link waarmee je het formulier bewerkt. Gebruik de link voor invullers."
        )
    return value


def embed_url(url: str) -> str:
    """De variant van een formulierlink die bedoeld is om in een pagina te tonen.

    Args:
        url: Link voor invullers.

    Returns:
        De link met de insluitparameter van Microsoft of Google; een link naar een
        andere dienst blijft ongewijzigd.
    """
    parts = urllib.parse.urlsplit(url)
    if parts.hostname in _MICROSOFT_HOSTS:
        extra = "embed"
    elif parts.hostname == _GOOGLE_HOST:
        extra = "embedded"
    else:
        return url
    query = [
        pair
        for pair in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        if pair[0] != extra
    ]
    return parts._replace(query=urllib.parse.urlencode([*query, (extra, "true")])).geturl()
