"""Foutmeldingen naar GlitchTip, alleen met toestemming van de gebruiker.

Studentprognose draait lokaal bij instellingen. Crasht de tool, dan horen we
dat alleen als iemand het meldt. Met deze module kan een gebruiker ervoor
kiezen om technische foutgegevens automatisch naar de GlitchTip-dienst van
CEDA te sturen (Sentry-compatibel, zie issue #336).

Uitgangspunten:

* **Standaard uit (opt-in).** Zonder expliciete ``"consent": true`` in
  ``configuration.json`` wordt er niets verstuurd.
* **Eén keuze per project.** De keuze staat in de projectconfiguratie onder
  ``error_reporting.consent`` en geldt voor de CLI en de GUI samen.
* **Geen gegevens.** Een melding bevat alleen het fouttype, een opgeschoonde
  foutmelding, de plek in de code (bestand binnen het pakket, functie,
  regelnummer), de versie, het onderdeel (cli/gui) en het besturingssysteem.
  Geen lokale variabelen, geen broncoderegels, geen invoerdata, geen paden
  naar gebruikersmappen, geen gebruikers- of computernaam en geen lijst met
  geïnstalleerde pakketten.
* **Nooit in de weg.** Verzenden gebeurt in een achtergrondthread met een
  harde tijdslimiet; elke fout tijdens het verzenden wordt ingeslikt.

We gebruiken bewust geen ``sentry-sdk``: die verzamelt standaard veel
(modules, hostnaam, breadcrumbs, lokale variabelen) en moet dan weer worden
dichtgezet. Hier bouwen we het event zelf op, zodat in één functie
(:func:`build_event`) leesbaar staat wat er wél meegaat.
"""

from __future__ import annotations

import json
import os
import platform
import re
import sys
import threading
import traceback
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone

#: Sleutel van het blok in ``configuration.json``.
CONFIG_KEY = "error_reporting"

#: Ontvangstadres (DSN) van het studentprognose-project in de GlitchTip-dienst
#: van CEDA. Staat bewust in de code en niet in ``configuration.json``: dan
#: kopieert ``studentprognose init`` hem niet naar elk project, en bereikt een
#: nieuw adres (bijv. van de playground naar productie) met de volgende release
#: alle projecten. Met een DSN kun je alleen meldingen insturen, niet lezen.
DSN = "https://5ca2297b842a48bba103f3f9e7f94bad@glitchtip.playground.sdp.surf.nl/1"

#: Omgevingsvariabele waarmee de GUI aangeeft dat de CLI als subprocess van
#: de GUI draait, zodat een melding het juiste onderdeel krijgt.
COMPONENT_ENV = "STUDENTPROGNOSE_COMPONENT"

#: Maximale tijd (seconden) die een melding de tool mag ophouden.
SEND_TIMEOUT = 2.0

#: Maximale lengte van de (opgeschoonde) foutmelding in een event.
_MAX_MESSAGE = 300

#: Maximaal aantal stackframes per event (de diepste frames blijven bewaard).
_MAX_FRAMES = 40

CONSENT_QUESTION = """\

──────────────────────────────────────────────────────────────────────
Foutmeldingen delen met CEDA?
──────────────────────────────────────────────────────────────────────
Als studentprognose vastloopt, kan de tool automatisch een technische
foutmelding sturen naar de GlitchTip-dienst van CEDA. Zo zien wij
fouten ook als niemand ze meldt, en kunnen we ze sneller oplossen.

Wat wordt verstuurd:  het type fout, een opgeschoonde foutmelding, de
                      plek in de code, de versie van studentprognose,
                      het onderdeel (CLI of GUI) en het besturingssysteem.
Wat níet:             je data, bestandsinhoud, studentgegevens of
                      andere persoonsgegevens uit je data, bestands-
                      paden, gebruikers- of computernaam, je IP-adres
                      of je geïnstalleerde pakketten.

Je IP-adres staat niet in de melding. De server ziet het wel bij het
verbinden, zoals bij elke internetverbinding.

Je keuze geldt voor dit project (CLI en GUI) en staat in
configuration/configuration.json. Later aanpassen:
  studentprognose --foutmeldingen aan|uit
"""

CONSENT_PROMPT = "Foutmeldingen delen met CEDA? [j/N]: "


# ─── Toestemming lezen en opslaan ──────────────────────────────────────────


def consent_from_config(config: dict | None) -> bool | None:
    """Lees de toestemming uit een (al geladen) configuratie.

    Args:
        config: De configuratie-dict, of ``None``.

    Returns:
        ``True`` (toestemming), ``False`` (geweigerd) of ``None`` (nog niet
        gevraagd). Elke andere waarde dan een bool telt als ``None``.
    """
    if not isinstance(config, dict):
        return None
    block = config.get(CONFIG_KEY)
    if not isinstance(block, dict):
        return None
    consent = block.get("consent")
    return consent if isinstance(consent, bool) else None


def _read_json(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_consent(config_path: str) -> bool | None:
    """Lees de toestemming uit het configuratiebestand van een project.

    Leest alleen het bestand zelf (geen package-defaults en geen validatie),
    zodat dit ook veilig werkt vanuit een crash-handler.

    Args:
        config_path: Pad naar ``configuration/configuration.json``.

    Returns:
        ``True``, ``False`` of ``None`` (nog niet gevraagd, of bestand
        ontbreekt/onleesbaar).
    """
    return consent_from_config(_read_json(config_path))


def save_consent(config_path: str, consent: bool) -> None:
    """Sla de keuze op in ``error_reporting.consent`` van het projectbestand.

    Alleen deze ene sleutel wordt gewijzigd; de rest van het bestand blijft
    inhoudelijk gelijk (opgeslagen met 4 spaties inspringing, zoals de GUI).

    Args:
        config_path: Pad naar ``configuration/configuration.json``.
        consent: De keuze van de gebruiker.

    Raises:
        FileNotFoundError: Als het configuratiebestand niet bestaat.
        ValueError: Als het bestand geen geldig JSON-object is.
    """
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ValueError(f"{config_path} bevat geen JSON-object.")
    block = config.get(CONFIG_KEY)
    if not isinstance(block, dict):
        block = {}
        config[CONFIG_KEY] = block
    block["consent"] = bool(consent)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=4)
        f.write("\n")


# ─── Vragen om toestemming (CLI) ───────────────────────────────────────────


def is_interactive(stdin=None) -> bool:
    """True als er een mens aan de terminal zit die een vraag kan beantwoorden.

    Scripts, notebooks, CI en de GUI (subprocess met ``stdin=DEVNULL``) zijn
    niet interactief: daar wordt nooit iets gevraagd.
    """
    stream = sys.stdin if stdin is None else stdin
    try:
        if not stream.isatty():
            return False
    except (AttributeError, ValueError):
        return False
    if os.environ.get("CI"):
        return False
    return True


def ask_consent(
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> bool | None:
    """Stel de toestemmingsvraag in de terminal.

    Returns:
        ``True`` bij ja, ``False`` bij nee of een lege invoer (standaard nee),
        ``None`` als de vraag werd afgebroken (Ctrl-C / einde invoer): dan
        wordt er niets opgeslagen en volgt de vraag bij een volgende run opnieuw.
    """
    print_fn(CONSENT_QUESTION)
    try:
        answer = input_fn(CONSENT_PROMPT).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print_fn("")
        return None
    return answer in ("j", "ja", "y", "yes")


def maybe_ask_consent(
    config_path: str,
    *,
    yes: bool = False,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
    stdin=None,
) -> bool | None:
    """Vraag om toestemming als dat nog niet gebeurd is en het kan.

    Er wordt alleen gevraagd als het projectbestand bestaat, er nog geen keuze
    in staat, ``--yes`` niet is meegegeven en er een interactieve terminal is.

    Args:
        config_path: Pad naar ``configuration/configuration.json``.
        yes: True bij ``--yes`` (geautomatiseerde run): nooit vragen.
        input_fn: Invoerfunctie (testbaar).
        print_fn: Uitvoerfunctie (testbaar).
        stdin: Invoerstroom voor de TTY-check (testbaar).

    Returns:
        De (eventueel net gemaakte) keuze, of ``None`` als er geen keuze is.
    """
    if not os.path.isfile(config_path):
        return None
    current = read_consent(config_path)
    if current is not None:
        return current
    if yes or not is_interactive(stdin):
        return None
    choice = ask_consent(input_fn=input_fn, print_fn=print_fn)
    if choice is None:
        return None
    try:
        save_consent(config_path, choice)
    except (OSError, ValueError) as exc:
        print_fn(f"Je keuze kon niet worden opgeslagen ({type(exc).__name__}).")
        return choice
    if choice:
        print_fn("Foutmeldingen delen staat aan. Uitzetten: studentprognose --foutmeldingen uit\n")
    else:
        print_fn("Er worden geen foutmeldingen gedeeld. Aanzetten: studentprognose --foutmeldingen aan\n")
    return choice


# ─── Event opbouwen (zonder gegevens) ──────────────────────────────────────

_QUOTED = re.compile(r"""(['"])(?:(?!\1).){0,500}?\1""")
_WIN_PATH = re.compile(r"[A-Za-z]:[\\/][^\s'\"]*")
_UNIX_PATH = re.compile(r"(?<![\w.])/(?:[^\s'\"/]+/)*[^\s'\"/]*")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_NUMBER = re.compile(r"\d[\d.,]*")


def scrub_text(text: str) -> str:
    """Verwijder alles uit een foutmelding dat data kan bevatten.

    Waarden tussen aanhalingstekens (kolomnamen, opleidingen, bestandsnamen),
    paden, e-mailadressen en getallen worden vervangen door een placeholder.
    Wat overblijft is de vaste tekst van de melding, bijv. ``KeyError``-tekst
    ``'<waarde>'`` of ``cannot convert <getal> to int``.

    Args:
        text: De oorspronkelijke foutmelding.

    Returns:
        De opgeschoonde, ingekorte tekst.
    """
    text = _QUOTED.sub("'<waarde>'", text)
    text = _EMAIL.sub("<e-mail>", text)
    text = _WIN_PATH.sub("<pad>", text)
    text = _UNIX_PATH.sub("<pad>", text)
    text = _NUMBER.sub("<getal>", text)
    text = " ".join(text.split())
    if len(text) > _MAX_MESSAGE:
        text = text[: _MAX_MESSAGE - 1] + "…"
    return text


#: Mappen waarbinnen het pad van een bronbestand vrijgegeven mag worden.
_SAFE_ROOTS = ("site-packages", "dist-packages")
_OWN_PACKAGES = ("studentprognose", "gui")


def safe_filename(path: str) -> tuple[str, bool]:
    """Maak van een absoluut bronpad een pad zonder gebruikersmappen.

    Args:
        path: ``frame.f_code.co_filename``.

    Returns:
        ``(pad, in_app)``: het pad vanaf het pakket (bijv.
        ``studentprognose/main.py`` of ``pandas/core/frame.py``) en of het
        bestand van studentprognose zelf is. Is er geen veilig anker, dan
        alleen de bestandsnaam.
    """
    parts = re.split(r"[\\/]+", path)
    for root in _SAFE_ROOTS:
        if root in parts:
            idx = len(parts) - 1 - parts[::-1].index(root)
            rel = parts[idx + 1 :]
            if rel:
                return "/".join(rel), rel[0] in _OWN_PACKAGES
    for pkg in _OWN_PACKAGES:
        if pkg in parts:
            idx = len(parts) - 1 - parts[::-1].index(pkg)
            # Alleen als het écht een pakketmap is (src/studentprognose, repo/gui).
            if idx + 1 < len(parts):
                return "/".join(parts[idx:]), True
    return (parts[-1] if parts else "<onbekend>"), False


def _package_version() -> str:
    try:
        from importlib.metadata import version

        return version("studentprognose")
    except Exception:
        return "onbekend"


def _frames(exc: BaseException) -> list[dict]:
    frames = []
    for summary in traceback.extract_tb(exc.__traceback__):
        filename, in_app = safe_filename(summary.filename)
        frames.append(
            {
                "filename": filename,
                "function": summary.name,
                "lineno": summary.lineno,
                "in_app": in_app,
            }
        )
    # Sentry-volgorde: oudste frame eerst, crashframe laatst.
    return frames[-_MAX_FRAMES:]


def _exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(chain) < 5:
        chain.append(current)
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return list(reversed(chain))


def build_event(exc: BaseException, *, component: str) -> dict:
    """Bouw een Sentry-event dat alleen technische informatie bevat.

    Dit is de enige plek die bepaalt wat er naar GlitchTip gaat.

    Args:
        exc: De opgetreden fout.
        component: Onderdeel waarin het misging (``"cli"``, ``"gui"``, ...).

    Returns:
        Een JSON-serialiseerbare dict volgens het Sentry-eventformaat.
    """
    values = []
    for item in _exception_chain(exc):
        values.append(
            {
                "type": type(item).__name__,
                "module": type(item).__module__,
                "value": scrub_text(str(item)),
                "stacktrace": {"frames": _frames(item)},
            }
        )
    return {
        "event_id": uuid.uuid4().hex,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "platform": "python",
        "level": "error",
        "logger": "studentprognose",
        "release": f"studentprognose@{_package_version()}",
        "tags": {"component": component},
        "contexts": {
            "os": {"name": platform.system() or "onbekend"},
            "runtime": {"name": "Python", "version": platform.python_version()},
        },
        "exception": {"values": values},
        # Expliciet leeg: geen hostnaam, gebruiker, IP-adres of modules. Let
        # op: GlitchTip vult ``user.ip_address`` zelf in vanuit de verbinding,
        # wat de client ook stuurt. Dat voorkom je alleen aan de serverkant
        # (zie docs/foutmeldingen.md, "IP-adres").
        "server_name": "",
        "user": {},
        "modules": {},
    }


# ─── Verzenden ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Endpoint:
    """Uit een DSN afgeleid ontvangstadres."""

    store_url: str
    public_key: str


def parse_dsn(dsn: str | None) -> Endpoint | None:
    """Zet een DSN (``https://<sleutel>@<host>/<project-id>``) om naar een endpoint.

    Returns:
        Het endpoint, of ``None`` bij een lege of ongeldige DSN.
    """
    if not dsn:
        return None
    try:
        parsed = urllib.parse.urlsplit(dsn.strip())
    except ValueError:
        return None
    project_id = parsed.path.strip("/").rsplit("/", 1)[-1]
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.username
        or not parsed.hostname
        or not project_id.isdigit()
    ):
        return None
    prefix = parsed.path.strip("/").rsplit("/", 1)[0] if "/" in parsed.path.strip("/") else ""
    netloc = parsed.hostname + (f":{parsed.port}" if parsed.port else "")
    base = f"{parsed.scheme}://{netloc}"
    if prefix:
        base += f"/{prefix}"
    return Endpoint(store_url=f"{base}/api/{project_id}/store/", public_key=parsed.username)


def _http_transport(endpoint: Endpoint, body: bytes, timeout: float) -> None:
    request = urllib.request.Request(
        endpoint.store_url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "User-Agent": f"studentprognose/{_package_version()}",
            "X-Sentry-Auth": (
                "Sentry sentry_version=7, "
                f"sentry_client=studentprognose/{_package_version()}, "
                f"sentry_key={endpoint.public_key}"
            ),
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response.read()


Transport = Callable[[Endpoint, bytes, float], None]


def send_event(
    event: dict,
    dsn: str | None,
    *,
    timeout: float = SEND_TIMEOUT,
    transport: Transport | None = None,
) -> bool:
    """Verstuur een event; houd de aanroeper hooguit ``timeout`` seconden op.

    Args:
        event: Het event uit :func:`build_event`.
        dsn: Het ontvangstadres.
        timeout: Maximale wachttijd in seconden.
        transport: Verzendfunctie (testbaar); standaard HTTP POST.

    Returns:
        True als het event binnen de tijd zonder fout is afgeleverd.
    """
    endpoint = parse_dsn(dsn)
    if endpoint is None:
        return False
    send = transport or _http_transport
    try:
        body = json.dumps(event).encode("utf-8")
    except (TypeError, ValueError):
        return False
    result = {"ok": False}

    def _worker() -> None:
        try:
            send(endpoint, body, timeout)
            result["ok"] = True
        except BaseException:  # noqa: BLE001 - verzenden mag nooit iets breken
            pass

    thread = threading.Thread(target=_worker, name="glitchtip-send", daemon=True)
    thread.start()
    thread.join(timeout)
    return result["ok"] and not thread.is_alive()


def report_exception(
    exc: BaseException,
    *,
    config_path: str | None,
    component: str | None = None,
    dsn: str | None = None,
    transport: Transport | None = None,
    timeout: float = SEND_TIMEOUT,
) -> bool:
    """Meld een fout aan GlitchTip, maar alleen met toestemming.

    Faalt nooit: elke fout in deze functie wordt ingeslikt.

    Args:
        exc: De opgetreden fout.
        config_path: Pad naar het projectbestand met de toestemming.
        component: Onderdeel; standaard uit :data:`COMPONENT_ENV`, anders ``"cli"``.
        dsn: Ontvangstadres; ``None`` = :data:`DSN` (testbaar).
        transport: Verzendfunctie (testbaar).
        timeout: Maximale wachttijd in seconden.

    Returns:
        True als de melding is afgeleverd.
    """
    try:
        if not config_path or read_consent(config_path) is not True:
            return False
        dsn = DSN if dsn is None else dsn
        if not dsn:
            return False
        component = component or os.environ.get(COMPONENT_ENV) or "cli"
        event = build_event(exc, component=component)
        return send_event(event, dsn, timeout=timeout, transport=transport)
    except Exception:  # noqa: BLE001
        return False


def status_text(config_path: str) -> str:
    """Leesbare status voor ``studentprognose --foutmeldingen status``."""
    if not os.path.isfile(config_path):
        return (
            f"Geen projectconfiguratie gevonden ({config_path}). Draai dit in een "
            "projectmap (zie `studentprognose init`) of geef -c <pad> mee."
        )
    consent = read_consent(config_path)
    label = {True: "aan", False: "uit", None: "nog niet gekozen (er wordt niets verstuurd)"}[
        consent
    ]
    endpoint = parse_dsn(DSN)
    target = urllib.parse.urlsplit(endpoint.store_url).hostname if endpoint else "geen (niets ingesteld)"
    return f"Foutmeldingen delen: {label}\nOntvanger: {target}\nConfiguratie: {config_path}"
