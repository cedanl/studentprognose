"""Inloggen en toegangscontrole voor de hostmodus (issue #350).

Drie varianten, te kiezen met ``STUDENTPROGNOSE_GUI_AUTH``:

* ``none`` (standaard) — geen inloggen. Elke browser krijgt bij het eerste
  bezoek automatisch een eigen, anonieme werkruimte; de sleutel daarvan staat
  in een ondertekende cookie, zodat niemand bij de werkruimte van een ander
  kan. Wie de cookie wist of een andere browser gebruikt, begint opnieuw.
* ``password`` — de app toont een eigen inlogpagina en controleert naam en
  wachtwoord tegen een gebruikersbestand (hashes, zie :mod:`gui.hosting`).
  De sessie staat in een ondertekende cookie.
* ``header`` — een proxy vóór de app (bijvoorbeeld de inlogvoorziening van het
  platform) regelt het inloggen en geeft de gebruikersnaam door in een header.

Elke route, ook de API- en dashboardroutes, gaat door :class:`AuthMiddleware`.
Met inloggen zijn alleen de inlogpagina, statische bestanden van NiceGUI/de
huisstijl en de gezondheidscheck vrij bereikbaar. Lokaal doet deze module niets.
"""

from __future__ import annotations

import hmac
import html
import re
import secrets
import time
from collections.abc import Callable
from urllib.parse import quote

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from gui import hosting

#: Sleutels in de (ondertekende) sessiecookie.
SESSION_USER = "sp_user"
SESSION_LOGIN_AT = "sp_login_at"
SESSION_ANON = "sp_anon"

#: Vorm van een anonieme gebruikerssleutel (``auth=none``).
_ANON_RE = re.compile(r"^anon-[0-9a-f]{32}$")

#: Paden die zonder inloggen bereikbaar zijn. ``/_nicegui/client/`` (uploads)
#: valt hier bewust buiten: dat hoort bij een ingelogde pagina.
_PUBLIC_EXACT = {"/login", "/healthz", "/favicon.ico"}
_PUBLIC_PREFIXES = ("/_nicegui/", "/_nicegui_ws/", "/gui-assets/")
_PROTECTED_PREFIXES = ("/_nicegui/client/",)


def is_public_path(path: str) -> bool:
    """True als ``path`` zonder inloggen bereikbaar mag zijn."""
    if path in _PUBLIC_EXACT:
        return True
    if path.startswith(_PROTECTED_PREFIXES):
        return False
    return path.startswith(_PUBLIC_PREFIXES)


THROTTLE = hosting.LoginThrottle()
_STORES: dict[str, hosting.UserStore] = {}


def user_store(config: hosting.HostingConfig | None = None) -> hosting.UserStore:
    """Het gebruikersbestand van deze server (bij ``auth=password``)."""
    cfg = config or hosting.get_config()
    path = cfg.users_file or ""
    if path not in _STORES:
        _STORES[path] = hosting.UserStore(path)
    return _STORES[path]


def user_from_request(
    request: Request, config: hosting.HostingConfig | None = None
) -> str | None:
    """Bepaal de ingelogde gebruiker van een verzoek.

    Returns:
        De gebruikersnaam, of ``None`` als er niemand (geldig) is ingelogd.
        Lokaal altijd ``None``.
    """
    cfg = config or hosting.get_config()
    if not cfg.hosted:
        return None
    if cfg.auth == "none":
        if "session" not in request.scope:
            return None
        anon = request.session.get(SESSION_ANON)
        return anon if isinstance(anon, str) and _ANON_RE.match(anon) else None
    if cfg.auth == "header":
        if cfg.proxy_secret is not None:
            sent = request.headers.get(hosting.PROXY_SECRET_HEADER, "")
            if not hmac.compare_digest(sent.encode(), cfg.proxy_secret.encode()):
                return None
        name = request.headers.get(cfg.auth_header, "").strip()
        return name if hosting.USERNAME_RE.match(name) else None

    if "session" not in request.scope:
        return None
    name = request.session.get(SESSION_USER)
    login_at = request.session.get(SESSION_LOGIN_AT)
    if not isinstance(name, str) or not isinstance(login_at, (int, float)):
        return None
    if time.time() - login_at > cfg.session_hours * 3600:
        return None
    # Een gebruiker die uit het bestand is gehaald, verliest direct de toegang.
    if name not in user_store(cfg).users():
        return None
    return name


def current_user() -> str | None:
    """De ingelogde gebruiker in de huidige pagina, actie of API-aanroep.

    NiceGUI bewaart het verzoek waarmee een pagina is geopend; ook bij een klik
    later is dat het verzoek van deze gebruiker.

    Returns:
        De gebruikersnaam, of ``None`` lokaal of buiten een verzoek.
    """
    if not hosting.is_hosted():
        return None
    from nicegui.storage import request_contextvar

    request = request_contextvar.get()
    if request is None:
        return None
    return user_from_request(request)


class AuthMiddleware(BaseHTTPMiddleware):
    """Laat alleen ingelogde gebruikers door, behalve op publieke paden.

    Args:
        app: De ASGI-app.
        resolve_user: Functie die bij een verzoek de gebruikersnaam geeft
            (``None`` = niet ingelogd). Standaard :func:`user_from_request`.
        login_page: True als de app een eigen inlogpagina heeft; dan gaat een
            niet-ingelogde browser daarheen in plaats van een foutmelding te krijgen.
        anonymous: True bij ``auth=none``: een browser zonder werkruimte krijgt
            er dan automatisch een (zie :func:`new_anonymous_id`).
    """

    def __init__(
        self,
        app,
        resolve_user: Callable[[Request], str | None] | None = None,
        login_page: bool = True,
        anonymous: bool = False,
    ) -> None:
        super().__init__(app)
        self._resolve = resolve_user or user_from_request
        self._login_page = login_page
        self._anonymous = anonymous

    async def dispatch(self, request: Request, call_next) -> Response:
        path = request.url.path
        if is_public_path(path) or self._resolve(request) is not None:
            return await call_next(request)
        if self._anonymous and "session" in request.scope:
            # Eerste bezoek zonder inloggen: eigen, nieuwe werkruimte. De
            # sessiemiddleware zet de sleutel in de (ondertekende) cookie.
            request.session[SESSION_ANON] = new_anonymous_id()
            return await call_next(request)
        is_page = (
            request.method == "GET"
            and not path.startswith("/api/")
            and not path.startswith("/_nicegui")
        )
        if is_page and self._login_page:
            return RedirectResponse(f"/login?next={quote(path)}", status_code=303)
        if is_page:
            return HTMLResponse(
                "<h1>Niet ingelogd</h1><p>Deze app is alleen bereikbaar via de "
                "inlogpagina van het platform.</p>",
                status_code=401,
            )
        return JSONResponse({"detail": "Niet ingelogd."}, status_code=401)


class UploadLimitMiddleware(BaseHTTPMiddleware):
    """Weiger te grote verzoeken vóórdat ze worden ingelezen (hostmodus).

    De browser controleert de grootte ook al bij het kiezen van een bestand,
    maar daar kan iemand omheen; dit is de controle aan de serverkant.

    Args:
        app: De ASGI-app.
        max_bytes: Maximale grootte van de inhoud van één verzoek.
    """

    def __init__(self, app, max_bytes: int) -> None:
        super().__init__(app)
        # Ruimte voor de formulierranden rond het bestand.
        self._max = max_bytes + 64 * 1024

    async def dispatch(self, request: Request, call_next) -> Response:
        if request.method in ("POST", "PUT", "PATCH"):
            length = request.headers.get("content-length")
            if length is None and request.headers.get("transfer-encoding"):
                return JSONResponse(
                    {"detail": "Upload zonder bekende grootte wordt niet geaccepteerd."},
                    status_code=411,
                )
            if length is not None and (not length.isdigit() or int(length) > self._max):
                return JSONResponse(
                    {"detail": "Het bestand is te groot."}, status_code=413
                )
        return await call_next(request)


def new_anonymous_id() -> str:
    """Nieuwe, niet te raden sleutel voor een anonieme werkruimte."""
    return f"anon-{secrets.token_hex(16)}"


def is_anonymous(username: str | None) -> bool:
    """True als ``username`` een anonieme werkruimte is (``auth=none``)."""
    return username is not None and _ANON_RE.match(username) is not None


def safe_next(target: str | None) -> str:
    """Alleen een pad binnen deze app als bestemming na inloggen (geen open redirect)."""
    if not target or not target.startswith("/") or target.startswith("//") or "\\" in target:
        return "/"
    return target


def render_login_page(*, error: str | None = None, username: str = "", next_url: str = "/") -> str:
    """HTML van de inlogpagina (zonder JavaScript, in de huisstijl)."""
    from gui import theme

    err = (
        f'<p class="err" role="alert">{html.escape(error)}</p>' if error else ""
    )
    return f"""<!DOCTYPE html>
<html lang="nl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Inloggen · Studentprognose</title>
<link rel="icon" href="/gui-assets/favicon.svg">
<style>
  @font-face {{ font-family:'Plus Jakarta Sans'; font-weight:400 700; font-display:swap;
               src:url('/gui-assets/fonts/plus-jakarta-sans.woff2') format('woff2'); }}
  body {{ margin:0; font-family:{theme.FONT_STACK}; background:{theme.PAGE}; color:{theme.INK}; }}
  header {{ background:#fff; border-bottom:1px solid {theme.LINE};
           padding:12px 20px; display:flex; align-items:center; gap:10px; }}
  header img {{ width:32px; height:32px; }}
  main {{ max-width:380px; margin:64px auto; background:#fff; border-radius:18px;
         padding:28px 28px 24px; border:1px solid {theme.LINE}; }}
  h1 {{ font-size:1.25rem; margin:0 0 4px; }}
  p.sub {{ margin:0 0 20px; color:{theme.MUTED}; font-size:.9rem; }}
  label {{ display:block; font-size:.85rem; font-weight:600; margin:14px 0 4px; }}
  input {{ width:100%; box-sizing:border-box; padding:10px 12px; font-size:1rem;
          border:1px solid {theme.SUBTLE}; border-radius:12px; font-family:inherit; }}
  input:focus {{ outline:2px solid {theme.ACCENT}; border-color:{theme.ACCENT}; }}
  button {{ margin-top:22px; width:100%; padding:11px; font-size:1rem; font-weight:600;
           color:#fff; background:{theme.ACCENT}; border:0; border-radius:999px; font-family:inherit; cursor:pointer; }}
  .err {{ background:{theme.TINT_ORANGE}; color:{theme.INK}; padding:10px 12px; border-radius:8px;
         font-size:.9rem; margin:0 0 8px; }}
</style></head>
<body>
<header><img src="/gui-assets/logo.svg" alt=""><strong>Studentprognose</strong></header>
<main>
  <h1>Inloggen</h1>
  <p class="sub">Log in met de gegevens die je van de organisatie hebt gekregen.</p>
  {err}
  <form method="post" action="/login">
    <input type="hidden" name="next" value="{html.escape(next_url)}">
    <label for="username">Gebruikersnaam</label>
    <input id="username" name="username" autocomplete="username" required autofocus
           value="{html.escape(username)}">
    <label for="password">Wachtwoord</label>
    <input id="password" name="password" type="password" autocomplete="current-password" required>
    <button type="submit">Inloggen</button>
  </form>
</main>
</body></html>"""


async def login_get(request: Request) -> Response:
    """Toon de inlogpagina (of ga door als je al bent ingelogd)."""
    next_url = safe_next(request.query_params.get("next"))
    if user_from_request(request) is not None:
        return RedirectResponse(next_url, status_code=303)
    return HTMLResponse(render_login_page(next_url=next_url))


async def login_post(request: Request) -> Response:
    """Controleer naam en wachtwoord en start een sessie."""
    form = await request.form()
    username = str(form.get("username") or "").strip()
    password = str(form.get("password") or "")
    next_url = safe_next(str(form.get("next") or "/"))

    wait = THROTTLE.seconds_locked(username)
    if wait:
        return HTMLResponse(
            render_login_page(
                error=f"Te veel mislukte pogingen. Probeer het over {wait} seconden opnieuw.",
                username=username,
                next_url=next_url,
            ),
            status_code=429,
        )

    import asyncio

    ok = hosting.USERNAME_RE.match(username) is not None and await asyncio.to_thread(
        user_store().authenticate, username, password
    )
    if not ok:
        THROTTLE.failure(username)
        return HTMLResponse(
            render_login_page(
                error="Gebruikersnaam of wachtwoord klopt niet.",
                username=username,
                next_url=next_url,
            ),
            status_code=401,
        )
    THROTTLE.success(username)
    # Nieuwe sessie (ook een nieuw sessie-id) tegen het overnemen van een
    # sessie die al vóór het inloggen bestond.
    request.session.clear()
    request.session[SESSION_USER] = username
    request.session[SESSION_LOGIN_AT] = time.time()
    return RedirectResponse(next_url, status_code=303)


async def logout(request: Request) -> Response:
    """Beëindig de sessie en ga terug naar de inlogpagina."""
    if "session" in request.scope:
        request.session.clear()
    return RedirectResponse("/login", status_code=303)


async def healthz(_request: Request) -> Response:
    """Gezondheidscheck voor het platform (zonder inloggen, zonder gegevens)."""
    return JSONResponse({"status": "ok"})


def install(app, config: hosting.HostingConfig | None = None) -> None:
    """Koppel inlogroutes en toegangscontrole aan de app (alleen hostmodus).

    Ook zonder inloggen (``auth=none``) loopt alles door de middleware: die
    geeft elke browser een eigen werkruimte en begrenst de uploadgrootte.

    Moet vóór ``ui.run`` worden aangeroepen: NiceGUI voegt daar de
    sessiemiddleware toe, die dan buiten deze middleware komt te liggen, zodat
    de sessie hier al gelezen kan worden.
    """
    cfg = config or hosting.get_config()
    if not cfg.hosted:
        return
    app.add_route("/healthz", healthz, methods=["GET"])
    if cfg.auth == "password":
        app.add_route("/login", login_get, methods=["GET"])
        app.add_route("/login", login_post, methods=["POST"])
        app.add_route("/logout", logout, methods=["GET"])
    if cfg.max_upload_bytes is not None:
        app.add_middleware(UploadLimitMiddleware, max_bytes=cfg.max_upload_bytes)
    app.add_middleware(
        AuthMiddleware,
        login_page=cfg.auth == "password",
        anonymous=cfg.auth == "none",
    )


def session_middleware_kwargs(config: hosting.HostingConfig) -> dict:
    """Instellingen voor de sessiecookie in hostmodus."""
    return {
        "max_age": config.session_hours * 3600,
        "same_site": "lax",
        "https_only": config.secure_cookie,
    }
