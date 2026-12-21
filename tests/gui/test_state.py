"""Tests voor gui.state.AppState — pure padlogica, geen NiceGUI nodig."""

import os

import pytest

from gui import hosting
from gui.state import AppState


def test_paths_none_without_project():
    state = AppState()
    assert state.project_dir is None
    assert state.config_path is None
    assert state.filtering_path is None
    assert state.output_dir is None
    assert state.is_initialised is False


def test_derived_paths(tmp_path):
    state = AppState(project_dir=str(tmp_path))
    assert state.config_path == os.path.join(
        str(tmp_path), "configuration", "configuration.json"
    )
    assert state.filtering_path == os.path.join(
        str(tmp_path), "configuration", "filtering", "base.json"
    )
    assert state.output_dir == os.path.join(str(tmp_path), "data", "output")


def test_is_initialised_reflects_config_file(tmp_path):
    state = AppState(project_dir=str(tmp_path))
    assert state.is_initialised is False

    config_file = tmp_path / "configuration" / "configuration.json"
    config_file.parent.mkdir(parents=True)
    config_file.write_text("{}", encoding="utf-8")

    assert state.is_initialised is True


def test_has_output_ignores_empty_leftover_files(tmp_path):
    # Een mislukte run in een oudere versie liet 0-byte-bestanden achter (#322).
    out = tmp_path / "data" / "output"
    out.mkdir(parents=True)
    (out / "output_first-years_cumulatief.xlsx").write_bytes(b"")
    state = AppState(project_dir=str(tmp_path))
    assert state.has_output is False
    (out / "output_first-years_cwf.xlsx").write_bytes(b"PK")
    assert state.has_output is True


# ── State per gebruiker (hostmodus, issue #350) ──────────────────────────────

@pytest.fixture
def hosted(tmp_path, monkeypatch):
    """Hostmodus met een te kiezen 'ingelogde' gebruiker."""
    from gui import auth, state

    config = hosting.HostingConfig(
        hosted=True, data_dir=str(tmp_path / "data"), storage_secret="s" * 40
    )
    hosting.set_config(config)
    monkeypatch.setattr(state, "REGISTRY", state._StateRegistry())
    who = {"user": None}
    monkeypatch.setattr(auth, "current_user", lambda: who["user"])
    yield who
    hosting.set_config(None)


def _make_project(root, name="studentprognose1"):
    project = os.path.join(root, name)
    os.makedirs(os.path.join(project, "configuration"))
    with open(os.path.join(project, "configuration", "configuration.json"), "w") as fh:
        fh.write("{}")
    return project


def test_local_mode_has_one_shared_state(monkeypatch):
    from gui import state

    hosting.set_config(hosting.HostingConfig())
    try:
        monkeypatch.setattr(state, "REGISTRY", state._StateRegistry())
        assert state.current_state() is state.current_state()
        assert state.current_state().root is None
    finally:
        hosting.set_config(None)


def test_two_users_see_only_their_own_project(hosted):
    """Acceptatiecriterium 2: gelijktijdige gebruikers zijn gescheiden."""
    from gui.state import STATE

    hosted["user"] = "anna"
    anna_project = _make_project(STATE.root)
    STATE.project_dir = anna_project
    STATE.config_saved = True

    hosted["user"] = "bob"
    assert STATE.project_dir is None
    assert STATE.is_initialised is False
    assert STATE.config_saved is False
    bob_project = _make_project(STATE.root)
    STATE.project_dir = bob_project

    hosted["user"] = "anna"
    assert STATE.project_dir == anna_project
    assert STATE.config_path.startswith(anna_project)
    assert STATE.config_saved is True

    hosted["user"] = "bob"
    assert STATE.output_dir.startswith(bob_project)


def test_user_cannot_activate_project_of_someone_else(hosted):
    from gui.state import STATE

    hosted["user"] = "anna"
    anna_project = _make_project(STATE.root)

    hosted["user"] = "bob"
    with pytest.raises(PermissionError):
        STATE.project_dir = anna_project
    with pytest.raises(PermissionError):
        STATE.project_dir = "/etc"
    with pytest.raises(PermissionError):
        STATE.project_dir = os.path.join(STATE.root, "..", "..")
    assert STATE.project_dir is None


def test_no_user_means_no_state(hosted):
    from gui.state import STATE, NoActiveUserError, user_settings

    with pytest.raises(NoActiveUserError):
        _ = STATE.project_dir
    with pytest.raises(NoActiveUserError):
        user_settings()


def test_active_project_survives_restart(hosted, monkeypatch):
    from gui import state
    from gui.state import STATE

    hosted["user"] = "anna"
    project = _make_project(STATE.root)
    STATE.project_dir = project
    STATE.wizard_mode = "cwf"

    # "Herstart": nieuwe registry, zelfde opslag.
    monkeypatch.setattr(state, "REGISTRY", state._StateRegistry())
    hosting.set_config(hosting.get_config())  # wist de instellingencache
    assert STATE.project_dir == project
    assert STATE.wizard_mode == "cwf"


def test_user_settings_are_personal(hosted):
    from gui.state import user_settings

    hosted["user"] = "anna"
    user_settings()["error_reporting_consent"] = True
    hosted["user"] = "bob"
    assert user_settings().get("error_reporting_consent") is None


def test_forget_and_active_projects(hosted):
    from gui import state
    from gui.state import STATE

    hosted["user"] = "anna"
    project = _make_project(STATE.root)
    STATE.project_dir = project
    assert state.REGISTRY.active_projects() == {project}
    state.REGISTRY.forget("anna")
    assert state.REGISTRY.active_projects() == set()


def test_project_of_absent_user_expires_while_server_keeps_running(hosted):
    """De bewaartermijn geldt ook zonder herstart van de server."""
    import time

    from gui import state
    from gui.state import STATE

    config = hosting.get_config()
    for name in ("anna", "bob"):
        hosted["user"] = name
        STATE.project_dir = _make_project(STATE.root)
    anna, bob = (state.REGISTRY.for_user(n).project_dir for n in ("anna", "bob"))
    old = time.time() - 8 * 86400
    for project in (anna, bob):
        for dirpath, _dirs, files in os.walk(project, topdown=False):
            for path in [os.path.join(dirpath, f) for f in files] + [dirpath]:
                os.utime(path, (old, old))
    for name in ("anna", "bob"):
        state.REGISTRY._seen[name] = old
        state.REGISTRY._marked[name] = (state.REGISTRY._users[name].project_dir, old)

    hosted["user"] = "bob"  # bob opent zijn project weer, zonder iets te wijzigen
    assert STATE.project_dir == bob
    # Ook zonder het geheugen (na een herstart) telt dat bezoek mee.
    assert hosting.cleanup_expired(config.data_dir, 7) == [anna]

    state.REGISTRY.forget_removed([anna])
    hosted["user"] = "anna"
    assert STATE.project_dir is None


def test_only_recently_used_projects_count_as_active(hosted):
    import time

    from gui import state
    from gui.state import STATE

    hosted["user"] = "anna"
    STATE.project_dir = _make_project(STATE.root)
    _ = STATE.project_dir
    assert state.REGISTRY.active_projects(now=time.time() + 60)
    assert not state.REGISTRY.active_projects(now=time.time() + 2 * 3600)


def test_root_guard_also_applies_at_construction(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(PermissionError):
        AppState(project_dir=str(tmp_path / "elders"), root=str(root))
    assert AppState(project_dir=str(root / "p"), root=str(root)).project_dir == str(root / "p")


def test_visit_without_project_leaves_nothing_on_disk(hosted):
    """Zonder inloggen opent elke browser de startpagina; dat mag geen mappen achterlaten."""
    from gui.state import STATE

    hosted["user"] = "anon-" + "b" * 32
    assert STATE.project_dir is None
    assert not os.path.exists(STATE.root)


def test_idle_states_are_evicted(hosted, monkeypatch):
    from gui import state
    from gui.state import STATE

    monkeypatch.setattr(state, "MAX_CACHED_STATES", 3)
    hosted["user"] = "met-project"
    project = _make_project(STATE.root)
    STATE.project_dir = project
    for i in range(5):
        hosted["user"] = f"bezoeker{i}"
        _ = STATE.project_dir
    assert len(state.REGISTRY._users) <= 3
    hosted["user"] = "met-project"
    assert STATE.project_dir == project
