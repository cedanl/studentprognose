"""Tests voor gui.auth — inloggen en toegangscontrole in hostmodus (issue #350).

Acceptatiecriterium 3: in hostmodus is de app alleen bereikbaar na inloggen,
ook de API- en dashboardroutes. We testen de echte middleware en inlogroutes
op een kleine Starlette-app met de sessiecookie zoals NiceGUI die gebruikt.
"""

import pytest
from starlette.applications import Starlette
from starlette.middleware.sessions import SessionMiddleware
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from gui import auth, hosting

SECRET = "s" * 40


def _ok(_request):
    return PlainTextResponse("ok")


def _app(config: hosting.HostingConfig) -> Starlette:
    app = Starlette(
        routes=[
            Route("/", _ok),
            Route("/run", _ok),
            Route("/api/upload-telbestand", _ok, methods=["POST"]),
            Route("/project-dashboards/{p:path}", _ok),
            Route("/_nicegui/client/{c}/upload/{u}", _ok, methods=["POST"]),
            Route("/_nicegui/3.14.0/static/app.js", _ok),
            Route("/gui-assets/favicon.svg", _ok),
            Route("/whoami", lambda r: PlainTextResponse(auth.user_from_request(r) or "-")),
        ]
    )
    auth.install(app, config)
    # Zoals NiceGUI: de sessiemiddleware ligt buiten de toegangscontrole.
    app.add_middleware(
        SessionMiddleware, secret_key=SECRET, **auth.session_middleware_kwargs(config)
    )
    return app


@pytest.fixture
def password_config(tmp_path):
    users = str(tmp_path / "users.txt")
    hosting.add_user(users, "anna", "wachtwoord-anna")
    hosting.add_user(users, "bob", "wachtwoord-bob")
    config = hosting.HostingConfig(
        hosted=True,
        data_dir=str(tmp_path / "data"),
        auth="password",
        users_file=users,
        storage_secret=SECRET,
        secure_cookie=False,  # TestClient praat http
        max_upload_mb=1,
    )
    hosting.set_config(config)
    auth.THROTTLE.success("anna")
    yield config
    hosting.set_config(None)


def _login(client, name="anna", password="wachtwoord-anna", next_url="/"):
    return client.post(
        "/login",
        data={"username": name, "password": password, "next": next_url},
        follow_redirects=False,
    )


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/"),
        ("GET", "/run"),
        ("POST", "/api/upload-telbestand"),
        ("GET", "/project-dashboards/a.html"),
        ("POST", "/_nicegui/client/x/upload/y"),
    ],
)
def test_everything_requires_login(password_config, method, path):
    client = TestClient(_app(password_config))
    response = client.request(method, path, follow_redirects=False)
    if method == "GET" and not path.startswith("/api"):
        assert response.status_code == 303
        assert response.headers["location"].startswith("/login?next=")
    else:
        assert response.status_code == 401


@pytest.mark.parametrize(
    "path", ["/login", "/healthz", "/_nicegui/3.14.0/static/app.js", "/gui-assets/favicon.svg"]
)
def test_public_paths_without_login(password_config, path):
    client = TestClient(_app(password_config))
    assert client.get(path).status_code == 200


def test_login_gives_access_everywhere(password_config):
    client = TestClient(_app(password_config))
    response = _login(client, next_url="/run")
    assert response.status_code == 303
    assert response.headers["location"] == "/run"
    assert client.get("/run").text == "ok"
    assert client.get("/project-dashboards/a.html").status_code == 200
    assert client.post("/api/upload-telbestand").status_code == 200
    assert client.get("/whoami").text == "anna"


def test_wrong_password_is_refused(password_config):
    client = TestClient(_app(password_config))
    response = _login(client, password="fout")
    assert response.status_code == 401
    assert "klopt niet" in response.text
    assert client.get("/", follow_redirects=False).status_code == 303


def test_repeated_failures_lock_the_account(password_config):
    client = TestClient(_app(password_config))
    for _ in range(5):
        _login(client, password="fout")
    response = _login(client)  # nu met het goede wachtwoord
    assert response.status_code == 429
    auth.THROTTLE.success("anna")


def test_logout_ends_session(password_config):
    client = TestClient(_app(password_config))
    _login(client)
    assert client.get("/whoami").text == "anna"
    client.get("/logout", follow_redirects=False)
    assert client.get("/", follow_redirects=False).status_code == 303


def test_two_users_have_separate_sessions(password_config):
    anna = TestClient(_app(password_config))
    bob = TestClient(_app(password_config))
    _login(anna)
    _login(bob, "bob", "wachtwoord-bob")
    assert anna.get("/whoami").text == "anna"
    assert bob.get("/whoami").text == "bob"


def test_removed_user_loses_access(password_config, tmp_path):
    import os
    import time

    client = TestClient(_app(password_config))
    _login(client)
    with open(password_config.users_file, encoding="utf-8") as fh:
        lines = [ln for ln in fh if not ln.startswith("anna:")]
    with open(password_config.users_file, "w", encoding="utf-8") as fh:
        fh.writelines(lines)
    future = time.time() + 10
    os.utime(password_config.users_file, (future, future))
    assert client.get("/", follow_redirects=False).status_code == 303


def test_tampered_cookie_is_not_accepted(password_config):
    client = TestClient(_app(password_config))
    client.cookies.set("session", "vervalst")
    assert client.get("/", follow_redirects=False).status_code == 303


def test_open_redirect_is_blocked(password_config):
    client = TestClient(_app(password_config))
    response = _login(client, next_url="//kwaadaardig.example")
    assert response.headers["location"] == "/"


@pytest.mark.parametrize(
    ("target", "expected"),
    [(None, "/"), ("", "/"), ("/run", "/run"), ("//x.nl", "/"), ("https://x.nl", "/"), ("/\\x", "/")],
)
def test_safe_next(target, expected):
    assert auth.safe_next(target) == expected


def test_upload_limit(password_config):
    client = TestClient(_app(password_config))
    _login(client)
    small = client.post("/api/upload-telbestand", content=b"x" * 1000)
    assert small.status_code == 200
    big = client.post("/api/upload-telbestand", content=b"x" * (2 * 1024 * 1024))
    assert big.status_code == 413


def test_session_expires(password_config, monkeypatch):
    import time

    client = TestClient(_app(password_config))
    _login(client)
    real = time.time
    monkeypatch.setattr(auth.time, "time", lambda: real() + 13 * 3600)
    assert client.get("/", follow_redirects=False).status_code == 303


# ── Inloggen via een proxy (header) ──────────────────────────────────────────


@pytest.fixture
def header_config(tmp_path):
    config = hosting.HostingConfig(
        hosted=True,
        data_dir=str(tmp_path / "data"),
        auth="header",
        storage_secret=SECRET,
        proxy_secret="proxy-geheim",
        secure_cookie=False,
    )
    hosting.set_config(config)
    yield config
    hosting.set_config(None)


def test_header_auth(header_config):
    client = TestClient(_app(header_config))
    good = {"X-Forwarded-User": "anna@instelling.nl", hosting.PROXY_SECRET_HEADER: "proxy-geheim"}
    assert client.get("/whoami", headers=good).text == "anna@instelling.nl"
    # Zonder header, met een ongeldige naam of om de proxy heen: geen toegang.
    assert client.get("/", follow_redirects=False).status_code == 401
    assert client.get("/", headers={**good, "X-Forwarded-User": "../x y"}).status_code == 401
    assert (
        client.get("/", headers={"X-Forwarded-User": "anna", hosting.PROXY_SECRET_HEADER: "fout"}).status_code
        == 401
    )
    # Geen eigen inlogpagina in deze modus.
    assert client.get("/login", headers=good).status_code == 404


def test_install_does_nothing_locally():
    app = Starlette(routes=[Route("/", _ok)])
    auth.install(app, hosting.HostingConfig())
    assert TestClient(app).get("/").text == "ok"


def test_user_from_request_none_locally():
    from starlette.requests import Request

    request = Request({"type": "http", "headers": [], "method": "GET", "path": "/"})
    assert auth.user_from_request(request, hosting.HostingConfig()) is None


def test_login_page_escapes_input():
    html = auth.render_login_page(error="<b>x</b>", username='"><script>', next_url="/")
    assert "<script>" not in html
    assert "&lt;b&gt;" in html
