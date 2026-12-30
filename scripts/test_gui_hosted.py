"""End-to-endtest van de gehoste GUI (issue #350).

Start de GUI in hostmodus (zonder echte server, via NiceGUI's gesimuleerde
browser) en controleert:

1. Twee gebruikers starten tegelijk de demo ("Probeer direct met demodata").
2. Met ``MAX_RUNS=1`` wacht de tweede run in de rij en start daarna vanzelf.
3. Beide demo's lopen van begin tot eind door, elk in de eigen opslagplek.
4. Elke gebruiker ziet op Resultaten het eigen project, kan het eigen
   dashboard openen en de uitkomsten als zip downloaden.
5. Daarna rekent de server de demo vooraf uit; een nieuwe deelnemer opent hem meteen.
6. De serverbestandskiezer ("Bladeren") is er niet.
7. Per inlogvariant:

   * ``--auth none`` (standaard, zoals in de workshop): geen inloggen nodig,
     elke browser een eigen werkruimte; een nieuwe browser ziet het project
     van een ander niet.
   * ``--auth password``: zonder inloggen geen toegang (ook de API en de
     dashboards niet); na uitloggen geen toegang meer.

Draait de echte CLI drie keer en downloadt de demodata van GitHub (eenmaal, gedeeld),
dus duurt het een paar minuten en is er internet nodig::

    uv run --extra gui python scripts/test_gui_hosted.py
    uv run --extra gui python scripts/test_gui_hosted.py --auth password

Exitcode 0 = geslaagd.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import io
import os
import sys
import shutil
import tempfile
import time
import zipfile
from collections.abc import Awaitable, Callable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_parser = argparse.ArgumentParser(description="End-to-endtest van de gehoste GUI.")
_parser.add_argument("--auth", choices=("none", "password"), default="none")
ARGS = _parser.parse_args()

WORK = tempfile.mkdtemp(prefix="sp-gui-hosted-")
os.environ.update(
    {
        "STUDENTPROGNOSE_GUI_MODE": "hosted",
        "STUDENTPROGNOSE_GUI_AUTH": ARGS.auth,
        "STUDENTPROGNOSE_GUI_DATA_DIR": os.path.join(WORK, "data"),
        "STUDENTPROGNOSE_GUI_STORAGE_SECRET": "test-" + "x" * 40,
        "STUDENTPROGNOSE_GUI_USERS_FILE": os.path.join(WORK, "users.txt"),
        "STUDENTPROGNOSE_GUI_MAX_RUNS": "1",
        "STUDENTPROGNOSE_GUI_SECURE_COOKIE": "false",  # gesimuleerd over http
        "NICEGUI_STORAGE_PATH": os.path.join(WORK, ".nicegui"),
    }
)

from gui import hosting  # noqa: E402

PASSWORDS = {"anna": "wachtwoord-anna", "bob": "wachtwoord-bob"}
if ARGS.auth == "password":
    for _name, _password in PASSWORDS.items():
        hosting.add_user(os.environ["STUDENTPROGNOSE_GUI_USERS_FILE"], _name, _password)

import httpx  # noqa: E402
from nicegui import core  # noqa: E402
from nicegui.storage import Storage  # noqa: E402
from nicegui.testing.user import User  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

# Buiten pytest faalt NiceGUI's app.reset() op storage.clear() (geen
# client-context). De opslag is in deze tijdelijke map toch leeg.
Storage.clear = lambda self: None  # type: ignore[method-assign]

TIMEOUT_S = 900


def _check(condition: bool, message: str) -> None:
    print(("OK   " if condition else "FOUT ") + message)
    if not condition:
        raise SystemExit(1)


def _new_browser() -> User:
    return User(
        httpx.AsyncClient(transport=httpx.ASGITransport(core.app), base_url="http://test")
    )


async def _start(user: User, name: str) -> str:
    """Log in (indien nodig), open de startpagina en geef de gebruikerssleutel."""
    from gui import auth

    if ARGS.auth == "password":
        response = await user.http_client.post(
            "/login", data={"username": name, "password": PASSWORDS[name], "next": "/"}
        )
        _check(response.status_code in (200, 303), f"{name} logt in")
    await user.open("/")
    # Zoals een deelnemer: eerst de vraag over foutmeldingen beantwoorden
    # (die opent bij het eerste bezoek aan een nieuwe werkruimte).
    await user.should_see("Nee, niet delen", retries=20)
    user.find("Nee, niet delen").click()
    with user as client:
        key = auth.user_from_request(client.request)
    _check(key is not None, f"{name} heeft een eigen werkruimte")
    if ARGS.auth == "none":
        _check(auth.is_anonymous(key), f"{name} werkt zonder inloggen")
    return key


def _outputs(key: str) -> list[str]:
    root = hosting.projects_root(key, create=False)
    return [
        p
        for p in glob.glob(os.path.join(root, "*", "data", "output", "output_*.xlsx"))
        if "prelim" not in os.path.basename(p)
    ]


async def _ready_demo(prepare: Callable[[], Awaitable[None]], user: User, key: str) -> None:
    """Reken de demo vooraf uit en controleer dat hij daarna meteen opent."""
    from gui import demo
    from gui.state import REGISTRY

    await prepare()
    _check(demo.is_ready(), "de server heeft de demo vooraf uitgerekend")
    before = REGISTRY.for_user(key).project_dir
    REGISTRY.for_user(key).project_dir = None
    await user.open("/")
    await user.should_see("opent meteen")
    start = time.time()
    user.find("Probeer direct met demodata").click()
    while time.time() - start < 20:
        await asyncio.sleep(0.2)
        if REGISTRY.for_user(key).project_dir is not None:
            break
    project = REGISTRY.for_user(key).project_dir
    _check(
        project is not None and project != before,
        f"de kant-en-klare demo opent in {time.time() - start:.1f} s",
    )
    _check(hosting.is_within(project, hosting.projects_root(key)), "als eigen kopie")
    _check(bool(glob.glob(os.path.join(project, "data", "output", "output_*_cwf.xlsx"))),
           "met alle uitkomsten")


async def main() -> None:
    from gui import demo
    from gui.run_queue import get_queue
    from gui.state import REGISTRY

    print(f"     inlogvariant: {ARGS.auth}")
    # Eerst zonder kant-en-klare demo: dan rekent elke demo zelf en is de wachtrij te testen.
    prepare = demo.prepare

    async def _not_yet() -> None:
        return None

    demo.prepare = _not_yet
    async with user_simulation(main_file=os.path.join(ROOT, "gui", "app.py")) as anna:
        if ARGS.auth == "password":
            for path in ("/", "/run", "/project-dashboards/x.html"):
                response = await anna.http_client.get(path, follow_redirects=False)
                _check(
                    response.status_code in (303, 401),
                    f"zonder inloggen geen toegang tot {path} ({response.status_code})",
                )
            response = await anna.http_client.post("/api/upload-telbestand?project_dir=/")
            _check(response.status_code == 401, "zonder inloggen geen upload-API")
        else:
            response = await anna.http_client.get("/", follow_redirects=False)
            _check(response.status_code == 200, "startpagina zonder inloggen")

        bob = _new_browser()
        anna_key = await _start(anna, "anna")
        bob_key = await _start(bob, "bob")
        _check(anna_key != bob_key, "anna en bob hebben elk een andere werkruimte")

        await bob.open("/wizard")
        await bob.should_not_see("Bladeren")
        _check(True, "geen serverbestandskiezer in de wizard")

        # Opnieuw openen: de gesimuleerde browser ruimt een pagina op die een
        # paar seconden stil is (een echte browser houdt de verbinding open).
        # Daardoor kan NiceGUI één keer "The parent slot of the element has
        # been deleted" loggen voor de timer van de vraag over foutmeldingen
        # op de opgeruimde pagina; dat hoort bij de simulatie, niet bij de app.
        await anna.open("/")
        anna.find("Probeer direct met demodata").click()
        await asyncio.sleep(0.5)
        await bob.open("/")
        bob.find("Probeer direct met demodata").click()

        start = time.time()
        saw_waiting = False
        max_running = 0
        while time.time() - start < TIMEOUT_S:
            await asyncio.sleep(1)
            queue = get_queue()
            saw_waiting = saw_waiting or queue.waiting_count > 0
            max_running = max(max_running, queue.running_count)
            # Ook wachten tot de runs klaar zijn: na de uitvoer komen de
            # dashboards nog.
            busy = queue.running_count + queue.waiting_count
            if not busy and _outputs(anna_key) and _outputs(bob_key):
                break
        print(f"     beide demo's klaar na {time.time() - start:.0f} s")
        _check(saw_waiting, "de tweede run wachtte in de rij")
        _check(max_running <= 1, "nooit meer runs tegelijk dan het maximum")
        _check(bool(_outputs(anna_key)), "demo van anna liep van begin tot eind")
        _check(bool(_outputs(bob_key)), "demo van bob liep van begin tot eind")

        a = REGISTRY.for_user(anna_key).project_dir
        b = REGISTRY.for_user(bob_key).project_dir
        _check(a is not None and b is not None and a != b, "elk een eigen project")
        _check(hosting.is_within(a, hosting.projects_root(anna_key)), "project anna in opslag anna")
        _check(hosting.is_within(b, hosting.projects_root(bob_key)), "project bob in opslag bob")

        # Na een demo gaat de app na 0,8 s naar Resultaten. De simulatie deelt
        # ui.navigate tussen alle gebruikers, dus wacht dat af: anders komt een
        # andere gebruiker op die pagina terecht.
        await asyncio.sleep(3)
        await anna.open("/output")
        await anna.should_see("Dashboards om te delen")
        await bob.open("/output")
        await bob.should_see("Dashboards om te delen")
        bob.find("Download uitkomsten").click()
        download = await bob.download.next(timeout=10)
        with zipfile.ZipFile(io.BytesIO(download.content)) as zf:
            names = zf.namelist()
        _check(
            any(n.startswith("output_") for n in names)
            and any(n.startswith("visualisations/") for n in names),
            f"bob downloadt zijn uitkomsten als zip ({len(names)} bestanden)",
        )

        vis = os.path.join(a, "data", "output", "visualisations")
        dashboards = glob.glob(os.path.join(vis, "**", "*.html"), recursive=True)
        _check(bool(dashboards), "dashboards gemaakt")
        rel = os.path.relpath(dashboards[0], vis)
        response = await anna.http_client.get(f"/project-dashboards/{rel}")
        _check(response.status_code == 200, "anna opent haar dashboard")

        if ARGS.auth == "password":
            await _ready_demo(prepare, bob, bob_key)
            await anna.http_client.get("/logout")
            response = await anna.http_client.get("/output", follow_redirects=False)
            _check(response.status_code == 303, "na uitloggen geen toegang meer")
        else:
            carla = _new_browser()
            carla_key = await _start(carla, "carla")
            _check(
                carla_key not in (anna_key, bob_key),
                "een nieuwe browser krijgt een nieuwe werkruimte",
            )
            _check(
                REGISTRY.for_user(carla_key).project_dir is None,
                "een nieuwe browser ziet het project van een ander niet",
            )
            response = await carla.http_client.get(f"/project-dashboards/{rel}")
            _check(
                response.status_code == 404,
                "een nieuwe browser kan andermans dashboard niet openen",
            )
            await _ready_demo(prepare, carla, carla_key)
    shutil.rmtree(WORK, ignore_errors=True)
    print("Geslaagd.")


if __name__ == "__main__":
    asyncio.run(main())
