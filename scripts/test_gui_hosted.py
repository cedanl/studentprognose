"""End-to-endtest van de gehoste GUI (issue #350).

Start de GUI in hostmodus (zonder echte server, via NiceGUI's gesimuleerde
browser) en controleert:

1. Zonder inloggen is de app niet bereikbaar, ook de dashboardroute niet.
2. Twee gebruikers loggen in en starten tegelijk de demo
   ("Probeer direct met demodata").
3. Met ``MAX_RUNS=1`` wacht de tweede run in de rij en start daarna vanzelf.
4. Beide demo's lopen van begin tot eind door, elk in de eigen opslagplek.
5. Elke gebruiker ziet op Resultaten het eigen project en kan het eigen
   dashboard openen.
6. De serverbestandskiezer ("Bladeren") is er niet; uitkomsten zijn als zip
   te downloaden; na uitloggen is er geen toegang meer.

Draait de echte CLI en downloadt de demodata van GitHub (eenmaal, gedeeld),
dus duurt het een à twee minuten en is er internet nodig::

    uv run --extra gui python scripts/test_gui_hosted.py

Exitcode 0 = geslaagd.
"""

from __future__ import annotations

import asyncio
import glob
import io
import os
import sys
import tempfile
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
WORK = tempfile.mkdtemp(prefix="sp-gui-hosted-")
os.environ.update(
    {
        "STUDENTPROGNOSE_GUI_MODE": "hosted",
        "STUDENTPROGNOSE_GUI_DATA_DIR": os.path.join(WORK, "data"),
        "STUDENTPROGNOSE_GUI_STORAGE_SECRET": "test-" + "x" * 40,
        "STUDENTPROGNOSE_GUI_USERS_FILE": os.path.join(WORK, "users.txt"),
        "STUDENTPROGNOSE_GUI_MAX_RUNS": "1",
        "STUDENTPROGNOSE_GUI_SECURE_COOKIE": "false",  # gesimuleerd over http
        "NICEGUI_STORAGE_PATH": os.path.join(WORK, ".nicegui"),
    }
)

from gui import hosting  # noqa: E402

USERS = {"anna": "wachtwoord-anna", "bob": "wachtwoord-bob"}
for _name, _password in USERS.items():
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


async def _login(user: User, name: str) -> None:
    response = await user.http_client.post(
        "/login", data={"username": name, "password": USERS[name], "next": "/"}
    )
    _check(response.status_code in (200, 303), f"{name} logt in")


def _outputs(name: str) -> list[str]:
    root = hosting.projects_root(name)
    return [
        p
        for p in glob.glob(os.path.join(root, "*", "data", "output", "output_*.xlsx"))
        if "prelim" not in os.path.basename(p)
    ]


async def main() -> None:
    from gui.run_queue import get_queue
    from gui.state import REGISTRY

    async with user_simulation(main_file=os.path.join(ROOT, "gui", "app.py")) as anna:
        for path in ("/", "/run", "/project-dashboards/x.html"):
            response = await anna.http_client.get(path, follow_redirects=False)
            _check(
                response.status_code in (303, 401),
                f"zonder inloggen geen toegang tot {path} ({response.status_code})",
            )
        response = await anna.http_client.post("/api/upload-telbestand?project_dir=/")
        _check(response.status_code == 401, "zonder inloggen geen upload-API")

        await _login(anna, "anna")
        bob = User(
            httpx.AsyncClient(transport=httpx.ASGITransport(core.app), base_url="http://test")
        )
        await _login(bob, "bob")
        await bob.open("/wizard")
        await bob.should_not_see("Bladeren")
        _check(True, "geen serverbestandskiezer in de wizard")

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
            if _outputs("anna") and _outputs("bob"):
                break
        print(f"     beide demo's klaar na {time.time() - start:.0f} s")
        _check(saw_waiting, "de tweede run wachtte in de rij")
        _check(max_running <= 1, "nooit meer runs tegelijk dan het maximum")
        _check(bool(_outputs("anna")), "demo van anna liep van begin tot eind")
        _check(bool(_outputs("bob")), "demo van bob liep van begin tot eind")

        a = REGISTRY.for_user("anna").project_dir
        b = REGISTRY.for_user("bob").project_dir
        _check(a is not None and b is not None and a != b, "elk een eigen project")
        _check(hosting.is_within(a, hosting.projects_root("anna")), "project anna in opslag anna")
        _check(hosting.is_within(b, hosting.projects_root("bob")), "project bob in opslag bob")

        await asyncio.sleep(1)
        await anna.open("/output")
        await anna.should_see("Interactieve dashboards")
        await bob.open("/output")
        await bob.should_see("Interactieve dashboards")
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

        await anna.http_client.get("/logout")
        response = await anna.http_client.get("/output", follow_redirects=False)
        _check(response.status_code == 303, "na uitloggen geen toegang meer")
    print("Geslaagd.")


if __name__ == "__main__":
    asyncio.run(main())
