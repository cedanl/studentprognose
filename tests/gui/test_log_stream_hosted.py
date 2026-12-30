"""Tests voor de hostmodus-controle vóór een run (issue #350).

Acceptatiecriterium 4: een gebruiker kan geen bestanden buiten de eigen
opslagplek lezen of schrijven, ook niet via paden in de configuratie.
"""

import asyncio
import json
import os
import sys
import time
from unittest.mock import MagicMock

import pytest

from gui import hosting


@pytest.fixture
def hosted(tmp_path, monkeypatch):
    from gui import auth, state

    hosting.set_config(
        hosting.HostingConfig(hosted=True, data_dir=str(tmp_path / "data"), storage_secret="s" * 40)
    )
    monkeypatch.setattr(state, "REGISTRY", state._StateRegistry())
    who = {"user": "anna"}
    monkeypatch.setattr(auth, "current_user", lambda: who["user"])
    yield who
    hosting.set_config(None)


def _project(root, paths=None):
    project = os.path.join(root, "studentprognose1")
    os.makedirs(os.path.join(project, "configuration"), exist_ok=True)
    with open(os.path.join(project, "configuration", "configuration.json"), "w") as fh:
        json.dump({"paths": paths or {}}, fh)
    return project


def test_run_in_own_project_is_allowed(hosted):
    from gui.components.log_stream import _hosted_refusal
    from gui.state import STATE

    project = _project(STATE.root, {"path_cumulative": "data/input/x.csv"})
    assert _hosted_refusal(project) is None


def test_run_with_config_path_outside_project_is_refused(hosted):
    from gui.components.log_stream import _hosted_refusal
    from gui.state import STATE

    project = _project(STATE.root, {"path_raw_october": "/etc/passwd"})
    refusal = _hosted_refusal(project)
    assert refusal is not None
    assert "path_raw_october" in refusal[0]


def test_run_in_project_of_other_user_is_refused(hosted):
    from gui.components.log_stream import _hosted_refusal
    from gui.state import STATE

    anna_project = _project(STATE.root)
    hosted["user"] = "bob"
    refusal = _hosted_refusal(anna_project)
    assert refusal is not None and "buiten je eigen opslagplek" in refusal[0]


def test_run_without_login_is_refused(hosted):
    from gui.components.log_stream import _hosted_refusal

    hosted["user"] = None
    refusal = _hosted_refusal("/tmp")
    assert refusal is not None and "niet meer ingelogd" in refusal[0]


# ── Hele run: wachtrij en tijdslimiet ────────────────────────────────────────


@pytest.fixture
def panel(monkeypatch):
    """ProcessPanel zonder echte pagina; onthoudt statussen en meldingen."""
    from gui.components import log_stream

    monkeypatch.setattr(log_stream.ProcessPanel, "_build", lambda self: None)
    p = log_stream.ProcessPanel(show_log=False)
    p._error_slot = MagicMock()
    p.statuses, p.errors = [], []
    p._set_status = p.statuses.append
    p._label = MagicMock()
    p._render_error_banner = lambda message, hint: p.errors.append(message)
    return p


@pytest.fixture
def queue():
    from gui.run_queue import RunQueue, reset_queue

    q = RunQueue(1)
    reset_queue(q)
    yield q
    reset_queue(None)


def test_config_changed_while_waiting_is_refused(hosted, panel, queue):
    """De padcontrole geldt ook als de configuratie tijdens het wachten wijzigt."""
    from gui.state import STATE

    project = _project(STATE.root, {"path_cumulative": "data/input/x.csv"})

    async def scenario():
        await queue.acquire("bob")
        run = asyncio.create_task(panel.run(["-d", "cwf"], cwd=project))
        while queue.waiting_count == 0:
            await asyncio.sleep(0.01)
        _project(STATE.root, {"path_cumulative": "/etc/passwd"})
        queue.release("bob")
        return await run

    assert asyncio.run(asyncio.wait_for(scenario(), 20)) == -1
    assert panel._process is None
    assert "path_cumulative" in panel.errors[0]
    assert queue.running_count == 0


@pytest.mark.skipif(os.name != "posix", reason="procesgroepen bestaan alleen op POSIX")
def test_run_over_time_limit_is_stopped_with_its_workers(
    hosted, panel, queue, monkeypatch, tmp_path
):
    """Ook een run die niet luistert naar stoppen, geeft zijn plek vrij."""
    from gui.components import log_stream
    from gui.state import STATE

    # Hoofdproces en werker negeren allebei het nette stopverzoek.
    script = tmp_path / "vastgelopen.py"
    script.write_text(
        "import signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "if len(sys.argv) == 2:\n"
        "    subprocess.Popen([sys.executable, sys.argv[0], sys.argv[1], 'werker'])\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    config = hosting.HostingConfig(
        hosted=True,
        data_dir=hosting.get_config().data_dir,
        storage_secret="s" * 40,
        run_timeout_minutes=1 / 60,  # één seconde
    )
    hosting.set_config(config)
    monkeypatch.setattr(log_stream, "locate_cli", lambda: sys.executable)
    monkeypatch.setattr(log_stream, "_KILL_GRACE_S", 0.5)
    project = _project(STATE.root)

    start = time.monotonic()
    code = asyncio.run(
        asyncio.wait_for(panel.run([str(script), "run"], cwd=project), 30)
    )
    assert code != 0
    assert time.monotonic() - start < 20
    assert "duurde langer dan" in panel.errors[0]
    assert panel.statuses[-1] == "failed"
    assert queue.running_count == 0


def test_log_opens_only_when_run_fails():
    from gui.components import log_stream

    panel = log_stream.ProcessPanel.__new__(log_stream.ProcessPanel)
    panel._log_box = MagicMock()
    panel._render_error_banner = MagicMock()
    panel._render_error("FileNotFoundError: x")
    panel._log_box.open.assert_called_once()
    panel._render_error_banner.assert_called_once()
