"""Hostmodus: de GUI als webapp voor meerdere gebruikers (issue #350).

Lokaal (de standaard) verandert er niets: één gebruiker, de app luistert op
``127.0.0.1`` en de bestandskiezer bladert door de eigen schijf. Met
``STUDENTPROGNOSE_GUI_MODE=hosted`` draait de GUI als gedeelde webapp:

* iedere gebruiker krijgt een eigen opslagplek
  (``<datamap>/users/<gebruiker>/``) met eigen projecten en instellingen.
  Standaard zonder inloggen: elke browser krijgt dan automatisch een eigen,
  anonieme werkruimte. Inloggen kan als optie (``AUTH=password`` of ``header``);
* de serverbestandskiezer is uit; bestanden komen alleen via uploaden binnen;
* runs gaan via een wachtrij met een maximum aantal tegelijk;
* projecten worden na een vaste bewaartermijn opgeruimd.

Alle instellingen komen uit omgevingsvariabelen; in de repo staan geen
servergegevens of geheimen. Deze module is pure logica (geen NiceGUI-pagina's),
zodat ze zonder draaiende server te testen is. Het inloggen zelf zit in
:mod:`gui.auth`.

Beheer vanaf de opdrachtregel (zie ``python -m gui.hosting --help``)::

    python -m gui.hosting hash-password
    python -m gui.hosting add-user users.txt anna
    python -m gui.hosting create-users users.txt 30 --prefix deelnemer
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import threading
import time
from collections.abc import Iterator, Mapping, MutableMapping
from dataclasses import dataclass

from gui import feedback

# ---------------------------------------------------------------------------
# Omgevingsvariabelen
# ---------------------------------------------------------------------------

ENV_PREFIX = "STUDENTPROGNOSE_GUI_"
ENV_MODE = ENV_PREFIX + "MODE"
ENV_HOST = ENV_PREFIX + "HOST"
ENV_PORT = ENV_PREFIX + "PORT"
ENV_DATA_DIR = ENV_PREFIX + "DATA_DIR"
ENV_AUTH = ENV_PREFIX + "AUTH"
ENV_USERS_FILE = ENV_PREFIX + "USERS_FILE"
ENV_AUTH_HEADER = ENV_PREFIX + "AUTH_HEADER"
ENV_PROXY_SECRET = ENV_PREFIX + "PROXY_SECRET"
ENV_STORAGE_SECRET = ENV_PREFIX + "STORAGE_SECRET"
ENV_MAX_RUNS = ENV_PREFIX + "MAX_RUNS"
ENV_THREADS_PER_RUN = ENV_PREFIX + "THREADS_PER_RUN"
ENV_RUN_TIMEOUT_MINUTES = ENV_PREFIX + "RUN_TIMEOUT_MINUTES"
ENV_RETENTION_DAYS = ENV_PREFIX + "RETENTION_DAYS"
ENV_MAX_UPLOAD_MB = ENV_PREFIX + "MAX_UPLOAD_MB"
ENV_SESSION_HOURS = ENV_PREFIX + "SESSION_HOURS"
ENV_SECURE_COOKIE = ENV_PREFIX + "SECURE_COOKIE"
ENV_DEMO_ZIP = ENV_PREFIX + "DEMO_ZIP"
ENV_FEEDBACK_URL = ENV_PREFIX + "FEEDBACK_URL"

#: Header waarmee een vertrouwde proxy het gedeelde geheim meestuurt.
PROXY_SECRET_HEADER = "X-Studentprognose-Proxy-Secret"

MODES = ("local", "hosted")
AUTH_METHODS = ("none", "password", "header")

#: Vaste poort, zodat de gedocumenteerde URL klopt.
DEFAULT_PORT = 8080
DEFAULT_RETENTION_DAYS = 7
DEFAULT_RUN_TIMEOUT_MINUTES = 30
DEFAULT_MAX_UPLOAD_MB = 100
DEFAULT_SESSION_HOURS = 12
DEFAULT_AUTH_HEADER = "X-Forwarded-User"


class HostingConfigError(ValueError):
    """Ongeldige of onvolledige hostinstellingen (met een leesbare uitleg)."""


@dataclass(frozen=True)
class HostingConfig:
    """Instellingen voor lokaal of gehost draaien.

    Attributes:
        hosted: True in hostmodus.
        host: Adres waarop de server luistert.
        port: Poort.
        data_dir: Opslagmap voor gebruikersdata (alleen hostmodus).
        auth: Inlogmethode: ``"none"`` (standaard; geen inloggen, elke browser
            een eigen anonieme werkruimte), ``"password"`` (eigen inlogpagina)
            of ``"header"`` (een proxy ervóór regelt het inloggen en geeft de
            gebruikersnaam door).
        users_file: Gebruikersbestand bij ``auth="password"``.
        auth_header: Header met de gebruikersnaam bij ``auth="header"``.
        proxy_secret: Optioneel geheim dat de proxy meestuurt (``auth="header"``),
            zodat een verzoek dat om de proxy heen gaat geweigerd wordt.
        storage_secret: Sleutel voor het ondertekenen van de sessiecookie.
        max_runs: Maximum aantal runs tegelijk (``None`` = onbeperkt).
        threads_per_run: Rekenkernen per run (``None`` = niet begrensd).
        run_timeout_minutes: Maximale duur van één run in minuten, zonder de
            wachttijd in de rij (``None`` = geen limiet, zoals lokaal).
        retention_days: Bewaartermijn van projecten in dagen.
        max_upload_mb: Maximale grootte van één upload in MB (``None`` = geen).
        session_hours: Geldigheid van een inlogsessie in uren.
        secure_cookie: Sessiecookie alleen over https versturen.
        demo_zip: Optioneel lokaal bestand met de demodata (geen download nodig).
        feedback_url: Formulier op de pagina Feedback, ook lokaal (``None`` = uit).
    """

    hosted: bool = False
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    data_dir: str | None = None
    auth: str = "none"
    users_file: str | None = None
    auth_header: str = DEFAULT_AUTH_HEADER
    proxy_secret: str | None = None
    storage_secret: str | None = None
    max_runs: int | None = None
    threads_per_run: int | None = None
    run_timeout_minutes: int | None = None
    retention_days: int = DEFAULT_RETENTION_DAYS
    max_upload_mb: int | None = None
    session_hours: int = DEFAULT_SESSION_HOURS
    secure_cookie: bool = True
    demo_zip: str | None = None
    feedback_url: str | None = feedback.DEFAULT_FORM_URL

    @property
    def max_upload_bytes(self) -> int | None:
        """Maximale uploadgrootte in bytes, of ``None`` zonder limiet."""
        return None if self.max_upload_mb is None else self.max_upload_mb * 1024 * 1024


def _int_env(env: Mapping[str, str], key: str, default: int | None, minimum: int) -> int | None:
    raw = (env.get(key) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise HostingConfigError(f"{key} moet een geheel getal zijn, niet {raw!r}.") from exc
    if value < minimum:
        raise HostingConfigError(f"{key} moet minstens {minimum} zijn, niet {value}.")
    return value


def _default_max_runs() -> int:
    """Standaard maximum runs tegelijk: de helft van de kernen, minstens 1."""
    return max(1, (os.cpu_count() or 2) // 2)


def load_hosting_config(environ: Mapping[str, str] | None = None) -> HostingConfig:
    """Lees de hostinstellingen uit de omgeving.

    Args:
        environ: Omgevingsvariabelen; standaard ``os.environ``.

    Returns:
        De instellingen. Zonder ``STUDENTPROGNOSE_GUI_MODE`` (of met ``local``)
        de lokale standaard, precies zoals de GUI altijd draaide.

    Raises:
        HostingConfigError: Bij een ongeldige of onvolledige hostconfiguratie.
            De app start dan niet, in plaats van onveilig te draaien.
    """
    env = os.environ if environ is None else environ
    mode = (env.get(ENV_MODE) or "local").strip().lower()
    if mode not in MODES:
        raise HostingConfigError(f"{ENV_MODE} moet 'local' of 'hosted' zijn, niet {mode!r}.")

    port = _int_env(env, ENV_PORT, DEFAULT_PORT, 1)
    assert port is not None
    try:
        feedback_url = feedback.parse_form_url(env.get(ENV_FEEDBACK_URL))
    except ValueError as exc:
        raise HostingConfigError(f"{ENV_FEEDBACK_URL} {exc}") from exc
    if mode == "local":
        # Lokaal altijd alleen op deze computer: zonder inloggen mag de app
        # niet vanaf het netwerk bereikbaar zijn.
        return HostingConfig(port=port, feedback_url=feedback_url)

    data_dir = (env.get(ENV_DATA_DIR) or "").strip()
    if not data_dir:
        raise HostingConfigError(
            f"In hostmodus is {ENV_DATA_DIR} verplicht: de map waarin de "
            "projecten van gebruikers worden opgeslagen."
        )
    storage_secret = (env.get(ENV_STORAGE_SECRET) or "").strip()
    if len(storage_secret) < 32:
        raise HostingConfigError(
            f"In hostmodus is {ENV_STORAGE_SECRET} verplicht, met minstens 32 "
            "tekens. Maak er een met: python -c \"import secrets; "
            "print(secrets.token_urlsafe(48))\""
        )

    auth = (env.get(ENV_AUTH) or "none").strip().lower()
    if auth not in AUTH_METHODS:
        raise HostingConfigError(
            f"{ENV_AUTH} moet 'none', 'password' of 'header' zijn, niet {auth!r}."
        )
    users_file = (env.get(ENV_USERS_FILE) or "").strip() or None
    if auth == "password" and not users_file:
        raise HostingConfigError(
            f"Bij {ENV_AUTH}=password is {ENV_USERS_FILE} verplicht. Maak het "
            "bestand met: python -m gui.hosting add-user <bestand> <naam>"
        )
    auth_header = (env.get(ENV_AUTH_HEADER) or DEFAULT_AUTH_HEADER).strip()
    proxy_secret = (env.get(ENV_PROXY_SECRET) or "").strip() or None

    secure_raw = (env.get(ENV_SECURE_COOKIE) or "true").strip().lower()
    if secure_raw not in ("true", "false", "1", "0", "yes", "no"):
        raise HostingConfigError(f"{ENV_SECURE_COOKIE} moet true of false zijn, niet {secure_raw!r}.")

    max_upload = _int_env(env, ENV_MAX_UPLOAD_MB, DEFAULT_MAX_UPLOAD_MB, 1)
    retention_days = _int_env(env, ENV_RETENTION_DAYS, DEFAULT_RETENTION_DAYS, 1) or 1
    # Zonder inloggen is de cookie de enige weg naar je werkruimte: laat hem
    # dan net zo lang gelden als de bewaartermijn van je projecten.
    default_hours = retention_days * 24 if auth == "none" else DEFAULT_SESSION_HOURS
    session_hours = _int_env(env, ENV_SESSION_HOURS, default_hours, 1) or 1
    return HostingConfig(
        hosted=True,
        host=(env.get(ENV_HOST) or "0.0.0.0").strip(),  # noqa: S104 (container)
        port=port,
        data_dir=os.path.abspath(data_dir),
        auth=auth,
        users_file=users_file,
        auth_header=auth_header,
        proxy_secret=proxy_secret,
        storage_secret=storage_secret,
        max_runs=_int_env(env, ENV_MAX_RUNS, _default_max_runs(), 1),
        threads_per_run=_int_env(env, ENV_THREADS_PER_RUN, None, 1),
        run_timeout_minutes=_int_env(
            env, ENV_RUN_TIMEOUT_MINUTES, DEFAULT_RUN_TIMEOUT_MINUTES, 1
        ),
        retention_days=retention_days,
        max_upload_mb=max_upload,
        session_hours=session_hours,
        secure_cookie=secure_raw in ("true", "1", "yes"),
        demo_zip=(env.get(ENV_DEMO_ZIP) or "").strip() or None,
        feedback_url=feedback_url,
    )


_CONFIG: HostingConfig | None = None


def get_config() -> HostingConfig:
    """De hostinstellingen van dit proces (eenmalig ingelezen)."""
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = load_hosting_config()
    return _CONFIG


def set_config(config: HostingConfig | None) -> None:
    """Zet de hostinstellingen expliciet (``None`` = opnieuw inlezen); voor tests."""
    global _CONFIG
    _CONFIG = config
    _SETTINGS_CACHE.clear()


def is_hosted() -> bool:
    """True als de GUI in hostmodus draait."""
    return get_config().hosted


# ---------------------------------------------------------------------------
# Wachtwoorden en gebruikersbestand
# ---------------------------------------------------------------------------

_HASH_ALGO = "pbkdf2_sha256"
_HASH_ITERATIONS = 600_000

#: Toegestane gebruikersnamen: kort, zonder spaties of scheidingstekens.
USERNAME_RE = re.compile(r"^[A-Za-z0-9._@+-]{1,128}$")


def hash_password(password: str, *, iterations: int = _HASH_ITERATIONS) -> str:
    """Maak een veilige hash van een wachtwoord (PBKDF2-SHA256 met salt).

    Args:
        password: Het wachtwoord.
        iterations: Aantal iteraties (lager alleen in tests).

    Returns:
        ``pbkdf2_sha256$<iteraties>$<salt>$<hash>`` (base64).
    """
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    b64 = base64.b64encode
    return f"{_HASH_ALGO}${iterations}${b64(salt).decode()}${b64(digest).decode()}"


def verify_password(password: str, stored: str) -> bool:
    """Controleer een wachtwoord tegen een hash uit :func:`hash_password`.

    Returns:
        True als het wachtwoord klopt; False bij een fout wachtwoord of een
        onleesbare hash.
    """
    try:
        algo, iterations, salt_b64, digest_b64 = stored.split("$")
        if algo != _HASH_ALGO:
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(digest_b64)
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, int(iterations)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


def parse_users(text: str) -> dict[str, str]:
    """Lees een gebruikersbestand: per regel ``naam:hash``.

    Lege regels en regels die met ``#`` beginnen tellen niet mee. Regels met
    een ongeldige naam worden overgeslagen.

    Returns:
        ``{gebruikersnaam: hash}``.
    """
    users: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        name, _, hashed = line.partition(":")
        name = name.strip()
        if USERNAME_RE.match(name) and hashed.strip():
            users[name] = hashed.strip()
    return users


class UserStore:
    """Gebruikersbestand dat opnieuw wordt ingelezen zodra het wijzigt.

    Zo kun je gebruikers toevoegen of verwijderen zonder de server te herstarten.
    """

    def __init__(self, path: str) -> None:
        self._path = path
        self._mtime: float | None = None
        self._users: dict[str, str] = {}
        self._lock = threading.Lock()

    def users(self) -> dict[str, str]:
        """Actuele ``{naam: hash}``; leeg als het bestand ontbreekt."""
        with self._lock:
            try:
                mtime = os.path.getmtime(self._path)
            except OSError:
                self._users, self._mtime = {}, None
                return {}
            if mtime != self._mtime:
                with open(self._path, encoding="utf-8") as fh:
                    self._users = parse_users(fh.read())
                self._mtime = mtime
            return dict(self._users)

    def authenticate(self, username: str, password: str) -> bool:
        """True als naam en wachtwoord kloppen."""
        stored = self.users().get(username)
        if stored is None:
            # Even duur als een echte controle, zodat de responstijd niet
            # verraadt of een gebruikersnaam bestaat.
            verify_password(password, _dummy_hash())
            return False
        return verify_password(password, stored)


_DUMMY: list[str] = []


def _dummy_hash() -> str:
    """Hash om tegen te controleren bij een onbekende naam (pas bij eerste gebruik)."""
    if not _DUMMY:
        _DUMMY.append(hash_password(secrets.token_urlsafe(16)))
    return _DUMMY[0]


def add_user(path: str, username: str, password: str) -> None:
    """Voeg een gebruiker toe aan het gebruikersbestand (of vervang het wachtwoord).

    Raises:
        ValueError: Bij een ongeldige gebruikersnaam of een te kort wachtwoord.
    """
    if not USERNAME_RE.match(username):
        raise ValueError(
            "Ongeldige gebruikersnaam: gebruik 1–128 letters, cijfers of . _ @ + -"
        )
    if len(password) < 8:
        raise ValueError("Het wachtwoord moet minstens 8 tekens hebben.")
    lines: list[str] = []
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            lines = [
                ln for ln in fh.read().splitlines()
                if ln.partition(":")[0].strip() != username
            ]
    lines.append(f"{username}:{hash_password(password)}")
    _write_private(path, "\n".join(lines) + "\n")


def create_users(path: str, count: int, prefix: str = "deelnemer") -> list[tuple[str, str]]:
    """Maak ``count`` gebruikers met een willekeurig wachtwoord (bijv. voor een workshop).

    Bestaande gebruikers met dezelfde naam krijgen een nieuw wachtwoord.

    Returns:
        ``[(naam, wachtwoord), ...]``: deel deze uit; het bestand bevat alleen hashes.
    """
    if count < 1:
        raise ValueError("Het aantal gebruikers moet minstens 1 zijn.")
    width = max(2, len(str(count)))
    created = [
        (f"{prefix}{i:0{width}d}", _readable_password()) for i in range(1, count + 1)
    ]
    for name, password in created:
        add_user(path, name, password)
    return created


def _readable_password() -> str:
    """Willekeurig wachtwoord zonder verwarrende tekens (0/O, 1/l/I)."""
    alphabet = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    return "-".join(
        "".join(secrets.choice(alphabet) for _ in range(4)) for _ in range(3)
    )


def _write_private(path: str, text: str) -> None:
    """Schrijf een bestand dat alleen de eigenaar mag lezen."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


class LoginThrottle:
    """Beperk het aantal mislukte inlogpogingen per gebruikersnaam.

    Na ``max_failures`` mislukte pogingen binnen ``window_s`` seconden is
    inloggen voor die naam ``lockout_s`` seconden geblokkeerd. Dat maakt raden
    van wachtwoorden onpraktisch, zonder dat een gebruiker lang buitengesloten wordt.
    """

    def __init__(self, max_failures: int = 5, window_s: float = 300, lockout_s: float = 60) -> None:
        self._max = max_failures
        self._window = window_s
        self._lockout = lockout_s
        self._failures: dict[str, list[float]] = {}
        self._locked_until: dict[str, float] = {}
        self._lock = threading.Lock()

    def seconds_locked(self, username: str, now: float | None = None) -> int:
        """Aantal seconden dat deze naam nog geblokkeerd is (0 = niet)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            until = self._locked_until.get(username.lower(), 0.0)
        return max(0, int(until - now + 0.999))

    def failure(self, username: str, now: float | None = None) -> None:
        """Registreer een mislukte poging."""
        now = time.monotonic() if now is None else now
        key = username.lower()
        with self._lock:
            recent = [t for t in self._failures.get(key, []) if now - t < self._window]
            recent.append(now)
            if len(recent) >= self._max:
                self._locked_until[key] = now + self._lockout
                recent = []
            self._failures[key] = recent

    def success(self, username: str) -> None:
        """Wis de mislukte pogingen na een geslaagde login."""
        with self._lock:
            self._failures.pop(username.lower(), None)
            self._locked_until.pop(username.lower(), None)


# ---------------------------------------------------------------------------
# Opslag per gebruiker
# ---------------------------------------------------------------------------

USERS_SUBDIR = "users"
PROJECTS_SUBDIR = "projects"
SETTINGS_FILE = "settings.json"
CACHE_SUBDIR = "cache"

#: Naam van een projectmap: dezelfde vorm als lokaal (zie :mod:`gui.run_history`).
PROJECT_PREFIX = "studentprognose"


def user_key(username: str) -> str:
    """Veilige, unieke mapnaam voor een gebruiker.

    Leesbaar deel (alleen veilige tekens) plus een stukje hash van de volledige
    naam, zodat twee namen die op elkaar lijken (``a.b`` en ``a_b``) nooit
    dezelfde map krijgen en een naam als ``..`` geen padtraversal kan geven.
    """
    readable = re.sub(r"[^a-z0-9]+", "-", username.lower()).strip("-")[:32] or "gebruiker"
    digest = hashlib.sha256(username.encode("utf-8")).hexdigest()[:12]
    return f"{readable}-{digest}"


def user_dir(username: str, config: HostingConfig | None = None) -> str:
    """Opslagplek van één gebruiker (``<datamap>/users/<sleutel>``).

    Raises:
        RuntimeError: Buiten hostmodus (lokaal is er geen gebruikersopslag).
    """
    cfg = config or get_config()
    if not cfg.hosted or not cfg.data_dir:
        raise RuntimeError("Gebruikersopslag bestaat alleen in hostmodus.")
    return os.path.join(cfg.data_dir, USERS_SUBDIR, user_key(username))


def projects_root(
    username: str, config: HostingConfig | None = None, *, create: bool = True
) -> str:
    """Map met de projecten van een gebruiker.

    Args:
        username: De gebruiker.
        config: Hostinstellingen (standaard die van dit proces).
        create: Maak de map aan. Met ``False`` ontstaat de map pas bij het
            eerste project; zo laat een bezoek zonder project (bijvoorbeeld een
            anonieme browser die alleen de startpagina opent) niets achter.
    """
    root = os.path.join(user_dir(username, config), PROJECTS_SUBDIR)
    if create:
        os.makedirs(root, exist_ok=True)
    return root


def is_within(path: str, root: str) -> bool:
    """True als ``path`` (na het oplossen van ``..`` en symlinks) in ``root`` ligt."""
    real_root = os.path.realpath(root)
    real_path = os.path.realpath(path)
    return real_path == real_root or real_path.startswith(real_root + os.sep)


def new_project_dir(
    root: str, now: datetime.datetime | None = None, *, create: bool = False
) -> str:
    """Nieuwe, nog niet bestaande projectmap ``studentprognose<tijdstempel>`` in ``root``.

    Bestaat de map voor deze seconde al, dan schuift de tijdstempel een
    seconde op, zodat de naam het vaste formaat houdt (zie :mod:`gui.run_history`).

    Args:
        root: Map waarin het project komt.
        now: Tijdstip voor de naam (standaard nu).
        create: Maak de map meteen aan. Dat gebeurt atomair, zodat twee
            tabbladen die in dezelfde seconde starten nooit dezelfde map krijgen.
    """
    moment = now or datetime.datetime.now()
    while True:
        candidate = os.path.join(root, f"{PROJECT_PREFIX}{moment:%Y%m%d%H%M%S}")
        if not os.path.exists(candidate):
            if not create:
                return candidate
            try:
                os.makedirs(candidate)
                return candidate
            except FileExistsError:
                pass
        moment += datetime.timedelta(seconds=1)


def list_projects(root: str) -> list[str]:
    """Projectmappen (met een configuratie) in ``root``, nieuwste eerst."""
    if not os.path.isdir(root):
        return []
    found = []
    for name in os.listdir(root):
        full = os.path.join(root, name)
        if os.path.isfile(os.path.join(full, "configuration", "configuration.json")):
            found.append(full)
    return sorted(found, key=os.path.getmtime, reverse=True)


class JsonSettings(MutableMapping):
    """Klein, blijvend instellingenbestand (JSON) voor één gebruiker.

    Gedraagt zich als ``app.storage.general``: lezen met ``get``/``[]``,
    schrijven met ``[]=``; elke wijziging wordt direct (atomair) opgeslagen.
    """

    def __init__(self, path: str) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._data: dict = {}
        try:
            with open(path, encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                self._data = loaded
        except (OSError, ValueError):
            self._data = {}

    def __getitem__(self, key: str):
        return self._data[key]

    def __setitem__(self, key: str, value) -> None:
        with self._lock:
            self._data[key] = value
            self._save()

    def __delitem__(self, key: str) -> None:
        with self._lock:
            del self._data[key]
            self._save()

    def __iter__(self) -> Iterator[str]:
        return iter(dict(self._data))

    def __len__(self) -> int:
        return len(self._data)

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self._path), exist_ok=True)
        _write_private(self._path, json.dumps(self._data, indent=2, ensure_ascii=False))


_SETTINGS_CACHE: dict[str, JsonSettings] = {}
_SETTINGS_LOCK = threading.Lock()


def settings_for(username: str) -> JsonSettings:
    """De (gedeelde, gecachte) instellingen van één gebruiker."""
    path = os.path.join(user_dir(username), SETTINGS_FILE)
    with _SETTINGS_LOCK:
        if path not in _SETTINGS_CACHE:
            _SETTINGS_CACHE[path] = JsonSettings(path)
        return _SETTINGS_CACHE[path]


def delete_user_data(username: str) -> None:
    """Verwijder alle data van een gebruiker: projecten, uitvoer en instellingen."""
    path = user_dir(username)
    with _SETTINGS_LOCK:
        _SETTINGS_CACHE.pop(os.path.join(path, SETTINGS_FILE), None)
    shutil.rmtree(path, ignore_errors=True)


#: Leeg bestand in een project; de wijzigingstijd is het laatste gebruik.
LAST_USED_FILE = ".laatst-gebruikt"


def mark_project_used(project_dir: str) -> None:
    """Leg vast dat een project nu gebruikt wordt (voor de bewaartermijn).

    Op schijf, zodat ook na een herstart bekend is wanneer iemand het project
    voor het laatst opende. Bestaat het project niet (meer), dan gebeurt er niets.
    """
    if not os.path.isdir(project_dir):
        return
    path = os.path.join(project_dir, LAST_USED_FILE)
    try:
        with open(path, "a", encoding="utf-8"):
            pass
        os.utime(path)
    except OSError:
        pass  # bijv. volle schijf: de gebruiker mag hier niets van merken


def _newest_mtime(path: str) -> float:
    """Meest recente wijzigingstijd van een map of iets daarin."""
    newest = os.path.getmtime(path)
    for dirpath, dirnames, filenames in os.walk(path):
        for name in dirnames + filenames:
            try:
                newest = max(newest, os.path.getmtime(os.path.join(dirpath, name)))
            except OSError:
                continue
    return newest


def cleanup_expired(
    data_dir: str,
    retention_days: int,
    *,
    now: float | None = None,
    keep: set[str] | None = None,
) -> list[str]:
    """Verwijder projecten die langer dan de bewaartermijn niet zijn gebruikt.

    Een project telt als gebruikt zolang er iets in is gewijzigd (upload,
    configuratie, run) of iemand het heeft geopend (:func:`mark_project_used`).
    Gebruikers zonder projecten en zonder recente
    activiteit verdwijnen helemaal, met hun instellingen.

    Args:
        data_dir: De datamap van de hostmodus.
        retention_days: Bewaartermijn in dagen.
        now: Huidige tijd (epoch-seconden); voor tests.
        keep: Projectmappen die nu in gebruik zijn en blijven staan.

    Returns:
        De verwijderde mappen.
    """
    now = time.time() if now is None else now
    limit = now - retention_days * 86400
    keep_real = {os.path.realpath(p) for p in (keep or set())}
    users_root = os.path.join(data_dir, USERS_SUBDIR)
    removed: list[str] = []
    if not os.path.isdir(users_root):
        return removed
    for user in os.listdir(users_root):
        udir = os.path.join(users_root, user)
        if not os.path.isdir(udir):
            continue
        proot = os.path.join(udir, PROJECTS_SUBDIR)
        if os.path.isdir(proot):
            for name in os.listdir(proot):
                pdir = os.path.join(proot, name)
                if not os.path.isdir(pdir) or os.path.realpath(pdir) in keep_real:
                    continue
                if _newest_mtime(pdir) < limit:
                    shutil.rmtree(pdir, ignore_errors=True)
                    removed.append(pdir)
        has_projects = os.path.isdir(proot) and bool(os.listdir(proot))
        if not has_projects and _newest_mtime(udir) < limit:
            with _SETTINGS_LOCK:
                _SETTINGS_CACHE.pop(os.path.join(udir, SETTINGS_FILE), None)
            shutil.rmtree(udir, ignore_errors=True)
            removed.append(udir)
    return removed


def demo_cache_path(config: HostingConfig | None = None) -> str | None:
    """Gedeelde cache voor de demodata-zip in hostmodus (``None`` lokaal).

    Zo downloadt de server de demodata één keer, ook als dertig deelnemers
    tegelijk op "Probeer direct met demodata" klikken.
    """
    cfg = config or get_config()
    if not cfg.hosted or not cfg.data_dir:
        return None
    return os.path.join(cfg.data_dir, CACHE_SUBDIR, "demo-data.zip")


# ---------------------------------------------------------------------------
# Veilig draaien van de CLI
# ---------------------------------------------------------------------------

#: Variabelen die het aantal rekenkernen van numerieke bibliotheken begrenzen.
#: Daarnaast zet :func:`subprocess_env` ``STUDENTPROGNOSE_MAX_CPU``, dat de
#: pipeline zelf respecteert (zie ``studentprognose.config.get_cpu_count``).
_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
)


def subprocess_env(
    base: Mapping[str, str] | None = None, config: HostingConfig | None = None
) -> dict[str, str]:
    """Omgeving voor een CLI-subprocess.

    In hostmodus gaan de hostinstellingen (waaronder de sessiesleutel) niet
    mee naar de CLI, en wordt het aantal rekenkernen per run begrensd als dat
    is ingesteld. Lokaal is de omgeving ongewijzigd.
    """
    cfg = config or get_config()
    env = dict(os.environ if base is None else base)
    if not cfg.hosted:
        return env
    env = {k: v for k, v in env.items() if not k.startswith(ENV_PREFIX)}
    env.pop("NICEGUI_STORAGE_PATH", None)
    if cfg.threads_per_run:
        for var in _THREAD_VARS:
            env[var] = str(cfg.threads_per_run)
        # Begrenst ook het aantal parallelle werkers van de pipeline zelf.
        env["STUDENTPROGNOSE_MAX_CPU"] = str(cfg.threads_per_run)
    return env


def config_paths_outside(config: dict | None, project_dir: str) -> list[str]:
    """Paden in de configuratie die buiten de projectmap wijzen.

    In hostmodus mag een run alleen bestanden in het eigen project lezen en
    schrijven. De paden in ``configuration.json`` zijn aanpasbaar, dus die
    controleren we vóór elke run.

    Args:
        config: Geladen projectconfiguratie.
        project_dir: De projectmap.

    Returns:
        ``["<sleutel>: <pad>", ...]`` voor elk pad dat buiten het project valt.
    """
    outside: list[str] = []
    paths = (config or {}).get("paths") or {}
    if not isinstance(paths, dict):
        return outside
    for key, value in paths.items():
        if not isinstance(value, str) or not value.strip():
            continue
        full = value if os.path.isabs(value) else os.path.join(project_dir, value)
        if not is_within(full, project_dir):
            outside.append(f"{key}: {value}")
    return outside


# ---------------------------------------------------------------------------
# Beheer vanaf de opdrachtregel
# ---------------------------------------------------------------------------


def _cli(argv: list[str] | None = None) -> int:
    import argparse
    import getpass

    parser = argparse.ArgumentParser(
        prog="python -m gui.hosting",
        description="Beheer gebruikers van de gehoste studentprognose-GUI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("hash-password", help="Vraag een wachtwoord en toon de hash.")
    p_add = sub.add_parser("add-user", help="Voeg één gebruiker toe (of wijzig het wachtwoord).")
    p_add.add_argument("users_file")
    p_add.add_argument("username")
    p_many = sub.add_parser(
        "create-users",
        help="Maak een reeks gebruikers met willekeurige wachtwoorden (bijv. voor een workshop).",
    )
    p_many.add_argument("users_file")
    p_many.add_argument("count", type=int)
    p_many.add_argument("--prefix", default="deelnemer")
    args = parser.parse_args(argv)

    try:
        if args.command == "hash-password":
            print(hash_password(getpass.getpass("Wachtwoord: ")))
        elif args.command == "add-user":
            password = getpass.getpass(f"Wachtwoord voor {args.username}: ")
            if password != getpass.getpass("Nogmaals: "):
                print("De wachtwoorden zijn niet gelijk.")
                return 1
            add_user(args.users_file, args.username, password)
            print(f"Gebruiker {args.username} opgeslagen in {args.users_file}.")
        elif args.command == "create-users":
            print("gebruikersnaam,wachtwoord")
            for name, password in create_users(args.users_file, args.count, args.prefix):
                print(f"{name},{password}")
    except ValueError as exc:
        print(f"Fout: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
