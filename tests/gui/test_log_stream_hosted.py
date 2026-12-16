"""Tests voor de hostmodus-controle vóór een run (issue #350).

Acceptatiecriterium 4: een gebruiker kan geen bestanden buiten de eigen
opslagplek lezen of schrijven, ook niet via paden in de configuratie.
"""

import json
import os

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
