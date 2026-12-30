"""De demo: instellingen, en gehost een kant-en-klaar exemplaar.

Lokaal rekent de demo zichzelf uit na een klik; dat duurt ongeveer een minuut. Gehost
zouden dertig deelnemers dan op elkaar wachten. De server rekent de demo daarom bij het
starten één keer uit, en geeft iedereen een eigen kopie. Zolang dat exemplaar er nog niet
is, draait de demo gewoon als run. Geen NiceGUI in deze module.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import shutil
import signal

from gui import demodata, filtering_io, hosting

logger = logging.getLogger(__name__)

#: Jaar en weken voor de demo-voorspelling (de demodata dekt 2020–2026).
DEMO_YEAR = "2024"
#: Om de week van begin januari tot na 1 mei, zodat Resultaten het seizoen kan
#: afspelen. Extra weken kosten nauwelijks tijd: het voorbereiden van de data is
#: het langzame deel en gebeurt maar één keer.
DEMO_WEEKS = tuple(range(2, 23, 2))

#: De demo scopt bewust op een subset (Master + Niet-EER) zodat de volledige
#: pipeline in seconden klaar is in plaats van minuten.
DEMO_FILTERING = {
    "filtering": {"programme": [], "herkomst": ["Niet-EER"], "examentype": ["Master"]}
}

#: Argumenten van de demo-run, na ``studentprognose``.
DEMO_ARGS = [
    "-d", "cwf", "-w", *(str(w) for w in DEMO_WEEKS), "-y", DEMO_YEAR, "--yes", "--dashboard",
]

_PREFIX = "demo-klaar-"


def apply_filtering(project_dir: str) -> None:
    """Zet het filter van de demo in een nieuw project."""
    filtering_io.save_filtering(
        os.path.join(project_dir, "configuration", "filtering", "base.json"), DEMO_FILTERING
    )


def _fingerprint() -> str:
    """Verandert zodra het pakket, de demodata of de demo-instellingen veranderen."""
    import studentprognose

    root = os.path.dirname(studentprognose.__file__)
    code = sorted(
        (os.path.relpath(os.path.join(folder, name), root), os.stat(os.path.join(folder, name)).st_size,
         int(os.stat(os.path.join(folder, name)).st_mtime))
        for folder, _dirs, names in os.walk(root)
        for name in names
        if name.endswith((".py", ".json", ".html"))
    )
    source = json.dumps([code, demodata.DEMO_SHA256, DEMO_ARGS, DEMO_FILTERING])
    return hashlib.sha256(source.encode()).hexdigest()[:16]


_READY_PATH: str | None = None


def ready_path(config: hosting.HostingConfig | None = None) -> str | None:
    """Waar het kant-en-klare exemplaar hoort te staan (``None`` lokaal)."""
    global _READY_PATH
    cfg = config or hosting.get_config()
    if not cfg.hosted or not cfg.data_dir:
        return None
    folder = os.path.join(cfg.data_dir, hosting.CACHE_SUBDIR)
    if _READY_PATH is None or os.path.dirname(_READY_PATH) != folder:
        _READY_PATH = os.path.join(folder, _PREFIX + _fingerprint())
    return _READY_PATH


def is_ready() -> bool:
    """True als de demo meteen kan openen."""
    path = ready_path()
    return path is not None and os.path.isdir(path)


def _copy_or_link(source: str, target: str) -> str:
    """Kopieer een bestand, maar deel de ruwe databestanden met een harde link.

    Die bestanden zijn het grootste deel van de demo. De pipeline leest ze alleen,
    en uploaden of verwijderen vervangt de link en niet de inhoud
    (:func:`gui.data_upload.write_file`). Zo blijft iedere kopie op zichzelf staan.
    """
    if f"{os.sep}input_raw{os.sep}" in source and source.endswith((".csv", ".xlsx")):
        try:
            os.link(source, target)
            return target
        except OSError:
            pass  # bestandssysteem zonder harde links, of het bestand bestaat al
    return shutil.copy2(source, target)


def copy_to(project_dir: str) -> None:
    """Zet een eigen kopie van het kant-en-klare exemplaar in ``project_dir``.

    Raises:
        OSError: Als het kopiëren niet lukt (bijvoorbeeld bij een volle schijf).
    """
    source = ready_path()
    if source is None:
        raise FileNotFoundError("er is geen kant-en-klare demo")
    shutil.copytree(source, project_dir, dirs_exist_ok=True, copy_function=_copy_or_link)
    os.utime(project_dir)  # begin van de bewaartermijn; de kopie neemt anders de oude datum over


async def _run_cli(args: list[str], cwd: str) -> None:
    from gui.process import locate_cli

    process = await asyncio.create_subprocess_exec(
        locate_cli(), *args, cwd=cwd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=hosting.subprocess_env(),
        start_new_session=True,
    )
    try:
        output, _ = await process.communicate()
    except asyncio.CancelledError:
        # De server stopt: laat het rekenwerk (ook de werkers) niet doorlopen.
        with contextlib.suppress(ProcessLookupError):
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
        raise
    if process.returncode != 0:
        tail = output.decode("utf-8", errors="replace")[-1500:]
        raise RuntimeError(f"studentprognose {args[0]} stopte met {process.returncode}: {tail}")


async def prepare() -> None:
    """Reken de demo uit als het kant-en-klare exemplaar er nog niet is.

    Een fout is niet erg: dan draait de demo bij een klik als gewone run.
    """
    target = await asyncio.to_thread(ready_path)
    if target is None or os.path.isdir(target):
        return
    building = f"{target}.bezig"
    try:
        await asyncio.to_thread(shutil.rmtree, building, True)
        os.makedirs(building)
        await _run_cli(["init"], building)
        apply_filtering(building)
        await asyncio.to_thread(
            demodata.obtain_demo_data, os.path.join(building, "data", "input_raw")
        )
        await _run_cli(DEMO_ARGS, building)
        os.replace(building, target)
        await asyncio.to_thread(_remove_older, target)
        logger.info("De demo staat klaar.")
    except Exception:  # noqa: BLE001 — de demo werkt ook zonder
        logger.exception("De demo vooraf uitrekenen is niet gelukt.")
        await asyncio.to_thread(shutil.rmtree, building, True)


def _remove_older(keep: str) -> None:
    """Verwijder exemplaren van een eerdere versie."""
    folder = os.path.dirname(keep)
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        if name.startswith(_PREFIX) and path != keep:
            shutil.rmtree(path, ignore_errors=True)
