"""Demodata downloaden en uitpakken.

De init-wizard (#266) biedt aan om de demodataset op te halen zodat een nieuw
project meteen te proberen is. De data komt uit een vaste GitHub-release, zodat een
nieuwe release de demo nooit onverwacht verandert. Het
uitpakken (:func:`extract_zip`) is losgekoppeld van het downloaden zodat het
getest kan worden.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable

from gui.data_upload import write_file

#: Release waaruit de demodata komt. Pas bij een nieuwe demodataset ook de controlesom aan
#: (``sha256sum demo-data.zip``).
DEMO_RELEASE = "v1.8.2"
DEMO_URL = (
    "https://github.com/cedanl/studentprognose/releases/download/"
    f"{DEMO_RELEASE}/demo-data.zip"
)
DEMO_SHA256 = "fa423b2abf3b17b4b8ce2cf6c0aa6e35d104e569274eedc9cbc005d6c841d32c"


def extract_zip(zip_path: str, dest_dir: str) -> list[str]:
    """Pak een zip veilig uit naar ``dest_dir``.

    Beschermt tegen "zip slip" (padtraversal): leden die buiten ``dest_dir``
    zouden landen worden overgeslagen.

    Args:
        zip_path: Pad naar het zip-bestand.
        dest_dir: Doelmap (wordt aangemaakt als die niet bestaat).

    Returns:
        De lijst van (relatieve) uitgepakte bestandsnamen.

    Raises:
        zipfile.BadZipFile: Als het bestand geen geldige zip is.
    """
    os.makedirs(dest_dir, exist_ok=True)
    dest_root = os.path.abspath(dest_dir)
    extracted: list[str] = []

    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if member.endswith("/"):
                continue
            target = os.path.abspath(os.path.join(dest_root, member))
            if not target.startswith(dest_root + os.sep):
                # Padtraversal — overslaan.
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            # Vervangen, niet overschrijven: een demo deelt deze bestanden (gui.demo).
            write_file(target, zf.read(member))
            extracted.append(member)

    return extracted


#: Maximale wachttijd (seconden) per netwerkstap. Zonder timeout blijft de wizard
#: bij een haperende verbinding eindeloos "bezig" zonder melding (#322).
DOWNLOAD_TIMEOUT_S = 30

#: Maximale totale downloadtijd (seconden). Een verbinding die blijft sijpelen
#: haalt de timeout per stap nooit, maar mag de gebruiker niet eindeloos laten
#: wachten (#322).
DOWNLOAD_MAX_SECONDS = 300


def download_file(
    url: str,
    dest_path: str,
    progress_cb: Callable[[float], None] | None = None,
    timeout: float = DOWNLOAD_TIMEOUT_S,
    max_seconds: float = DOWNLOAD_MAX_SECONDS,
) -> None:
    """Download ``url`` naar ``dest_path`` met optionele voortgang.

    Args:
        url: Bron-URL.
        dest_path: Doelbestand.
        progress_cb: Callback met een fractie 0.0–1.0 (of ``-1`` als de grootte
            onbekend is). Optioneel.
        timeout: Maximale wachttijd in seconden voor verbinden en voor elk
            gelezen blok.
        max_seconds: Maximale totale duur van de download in seconden.

    Raises:
        urllib.error.URLError: Bij netwerkfouten.
        TimeoutError: Als de server te lang niets terugstuurt, of als de hele
            download langer duurt dan ``max_seconds``.
    """
    import urllib.request

    deadline = time.monotonic() + max_seconds
    with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 (vaste https-URL)
        total = int(response.headers.get("Content-Length", 0))
        read = 0
        chunk = 64 * 1024
        with open(dest_path, "wb") as out:
            while True:
                block = response.read(chunk)
                if not block:
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"de download duurde langer dan {int(max_seconds)} seconden"
                    )
                out.write(block)
                read += len(block)
                if progress_cb is not None:
                    progress_cb(read / total if total else -1)


_CACHE_LOCK = threading.Lock()


def _check(path: str, sha256: str | None) -> None:
    """Controleer of ``path`` precies de verwachte demodata is.

    Raises:
        zipfile.BadZipFile: Als het bestand afwijkt of geen zip is.
    """
    if not _is_expected(path, sha256):
        raise zipfile.BadZipFile("de gedownloade demodata is niet het verwachte bestand")


def _is_expected(path: str, sha256: str | None) -> bool:
    if not os.path.isfile(path) or not zipfile.is_zipfile(path):
        return False
    if sha256 is None:
        return True
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest() == sha256


def obtain_demo_data(
    dest_dir: str,
    progress_cb: Callable[[float], None] | None = None,
    *,
    cache_path: str | None = None,
    local_zip: str | None = None,
    url: str = DEMO_URL,
    sha256: str | None = DEMO_SHA256,
) -> list[str]:
    """Haal de demodata op en pak hem uit naar ``dest_dir``.

    Lokaal: download naar een tijdelijk bestand, zoals altijd. In hostmodus
    (#350) wordt de zip één keer gedownload naar een gedeelde cache, zodat
    dertig deelnemers die tegelijk de demo starten de server niet dertig keer
    laten downloaden. Met een lokaal zip-bestand (``local_zip``) is er geen
    internetverbinding nodig.

    Args:
        dest_dir: Doelmap (meestal ``<project>/data/input_raw``).
        progress_cb: Voortgang 0.0–1.0 (zie :func:`download_file`).
        cache_path: Pad voor de gedeelde cache; standaard uit de hostinstellingen
            (``None`` lokaal = geen cache).
        local_zip: Lokale zip met de demodata; standaard uit de hostinstellingen.
        url: Download-URL.
        sha256: Verwachte controlesom van de download (``None`` = niet controleren).

    Returns:
        De uitgepakte bestandsnamen.
    """
    from gui import hosting

    config = hosting.get_config()
    if cache_path is None:
        cache_path = hosting.demo_cache_path(config)
    if local_zip is None:
        local_zip = config.demo_zip

    if local_zip:
        if progress_cb is not None:
            progress_cb(1.0)
        return extract_zip(local_zip, dest_dir)

    if cache_path is None:
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = os.path.join(tmp, "demo-data.zip")
            download_file(url, zip_path, progress_cb=progress_cb)
            _check(zip_path, sha256)
            return extract_zip(zip_path, dest_dir)

    # Eén download tegelijk; wie wacht, gebruikt daarna de cache.
    with _CACHE_LOCK:
        if not _is_expected(cache_path, sha256):
            _download_to_cache(url, cache_path, progress_cb, sha256)
    if progress_cb is not None:
        progress_cb(1.0)
    return extract_zip(cache_path, dest_dir)


def _download_to_cache(
    url: str,
    cache_path: str,
    progress_cb: Callable[[float], None] | None,
    sha256: str | None,
) -> None:
    """Download naar ``cache_path`` via een tijdelijk bestand (nooit half)."""
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    partial = f"{cache_path}.part"
    try:
        download_file(url, partial, progress_cb=progress_cb)
        _check(partial, sha256)
        os.replace(partial, cache_path)
    finally:
        if os.path.exists(partial):
            os.remove(partial)
