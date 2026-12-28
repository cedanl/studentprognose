"""Tests voor gui.hosting — hostinstellingen, gebruikers en opslag (issue #350)."""

import os
import time
import zipfile

import pytest

from gui import hosting

SECRET = "x" * 40


def _hosted_env(tmp_path, **extra):
    env = {
        hosting.ENV_MODE: "hosted",
        hosting.ENV_DATA_DIR: str(tmp_path / "data"),
        hosting.ENV_STORAGE_SECRET: SECRET,
        hosting.ENV_USERS_FILE: str(tmp_path / "users.txt"),
    }
    env.update(extra)
    return env


@pytest.fixture
def hosted(tmp_path):
    """Zet de hostmodus aan voor de duur van een test."""
    config = hosting.load_hosting_config(_hosted_env(tmp_path))
    hosting.set_config(config)
    yield config
    hosting.set_config(None)


# ── Instellingen ─────────────────────────────────────────────────────────────


def test_default_is_local_and_unchanged():
    config = hosting.load_hosting_config({})
    assert config.hosted is False
    assert config.host == "127.0.0.1"
    assert config.port == 8080
    assert config.max_runs is None
    assert config.max_upload_bytes is None


def test_local_mode_ignores_host_env_and_stays_on_localhost():
    # Zonder inloggen mag de lokale app nooit op het netwerk luisteren.
    config = hosting.load_hosting_config(
        {hosting.ENV_MODE: "local", hosting.ENV_HOST: "0.0.0.0"}
    )
    assert config.host == "127.0.0.1"


def test_hosted_config_from_env(tmp_path):
    config = hosting.load_hosting_config(
        _hosted_env(
            tmp_path,
            **{
                hosting.ENV_MAX_RUNS: "3",
                hosting.ENV_RETENTION_DAYS: "14",
                hosting.ENV_MAX_UPLOAD_MB: "50",
                hosting.ENV_THREADS_PER_RUN: "2",
                hosting.ENV_SECURE_COOKIE: "false",
            },
        )
    )
    assert config.hosted is True
    assert config.host == "0.0.0.0"
    assert config.data_dir == str(tmp_path / "data")
    assert config.auth == "none"  # standaard: geen inloggen
    assert config.max_runs == 3
    assert config.retention_days == 14
    assert config.max_upload_bytes == 50 * 1024 * 1024
    assert config.threads_per_run == 2
    assert config.secure_cookie is False


@pytest.mark.parametrize(
    ("override", "fragment"),
    [
        ({hosting.ENV_MODE: "cloud"}, "MODE"),
        ({hosting.ENV_DATA_DIR: ""}, "DATA_DIR"),
        ({hosting.ENV_STORAGE_SECRET: "kort"}, "STORAGE_SECRET"),
        ({hosting.ENV_AUTH: "ldap"}, "AUTH"),
        ({hosting.ENV_AUTH: "password", hosting.ENV_USERS_FILE: ""}, "USERS_FILE"),
        ({hosting.ENV_MAX_RUNS: "0"}, "MAX_RUNS"),
        ({hosting.ENV_MAX_RUNS: "veel"}, "MAX_RUNS"),
        ({hosting.ENV_SECURE_COOKIE: "misschien"}, "SECURE_COOKIE"),
    ],
)
def test_invalid_hosted_config_refuses_to_start(tmp_path, override, fragment):
    with pytest.raises(hosting.HostingConfigError, match=fragment):
        hosting.load_hosting_config(_hosted_env(tmp_path, **override))


def test_no_login_is_the_default_and_needs_no_users_file(tmp_path):
    env = _hosted_env(tmp_path, **{hosting.ENV_USERS_FILE: ""})
    config = hosting.load_hosting_config(env)
    assert config.auth == "none"
    assert config.users_file is None
    assert hosting.HostingConfig().auth == "none"


def test_session_length_follows_retention_without_login(tmp_path):
    none = hosting.load_hosting_config(
        _hosted_env(tmp_path, **{hosting.ENV_RETENTION_DAYS: "3"})
    )
    assert none.session_hours == 72
    password = hosting.load_hosting_config(
        _hosted_env(tmp_path, **{hosting.ENV_AUTH: "password"})
    )
    assert password.session_hours == 12
    explicit = hosting.load_hosting_config(
        _hosted_env(tmp_path, **{hosting.ENV_SESSION_HOURS: "5"})
    )
    assert explicit.session_hours == 5


def test_projects_root_can_be_computed_without_creating(hosted):
    root = hosting.projects_root("anna", create=False)
    assert not os.path.exists(root)
    assert hosting.projects_root("anna") == root and os.path.isdir(root)


def test_header_auth_needs_no_users_file(tmp_path):
    env = _hosted_env(tmp_path, **{hosting.ENV_AUTH: "header", hosting.ENV_USERS_FILE: ""})
    config = hosting.load_hosting_config(env)
    assert config.auth == "header"
    assert config.auth_header == "X-Forwarded-User"


def test_no_secrets_or_server_values_in_repo_defaults():
    # Acceptatiecriterium 5: alles komt uit de omgeving.
    config = hosting.HostingConfig()
    assert config.storage_secret is None
    assert config.data_dir is None
    assert config.users_file is None
    assert config.proxy_secret is None


# ── Wachtwoorden en gebruikers ───────────────────────────────────────────────


def test_password_hash_roundtrip():
    stored = hosting.hash_password("geheim-wachtwoord", iterations=1000)
    assert stored.startswith("pbkdf2_sha256$1000$")
    assert "geheim-wachtwoord" not in stored
    assert hosting.verify_password("geheim-wachtwoord", stored)
    assert not hosting.verify_password("fout", stored)


@pytest.mark.parametrize("stored", ["", "onzin", "md5$1$a$b", "pbkdf2_sha256$x$y$z"])
def test_verify_password_rejects_garbage(stored):
    assert hosting.verify_password("iets", stored) is False


def test_parse_users_skips_comments_and_invalid_names():
    text = "# beheer\nanna:hash1\n\n../evil:hash2\nbob : hash3\ngeenhash:\n"
    assert hosting.parse_users(text) == {"anna": "hash1", "bob": "hash3"}


def test_add_user_and_authenticate(tmp_path):
    path = str(tmp_path / "users.txt")
    hosting.add_user(path, "anna", "wachtwoord1")
    hosting.add_user(path, "bob", "wachtwoord2")
    hosting.add_user(path, "anna", "nieuwwachtwoord")  # vervangt
    store = hosting.UserStore(path)
    assert set(store.users()) == {"anna", "bob"}
    assert store.authenticate("anna", "nieuwwachtwoord")
    assert not store.authenticate("anna", "wachtwoord1")
    assert not store.authenticate("onbekend", "wachtwoord1")
    # Alleen de eigenaar mag het bestand lezen (POSIX-rechten; Windows kent
    # die niet, daar regelt de map de toegang).
    if os.name == "posix":
        assert oct(os.stat(path).st_mode & 0o777) == "0o600"


@pytest.mark.parametrize(("name", "password"), [("a b", "wachtwoord"), ("anna", "kort")])
def test_add_user_validates_input(tmp_path, name, password):
    with pytest.raises(ValueError):
        hosting.add_user(str(tmp_path / "u.txt"), name, password)


def test_user_store_reloads_after_change(tmp_path):
    path = str(tmp_path / "users.txt")
    hosting.add_user(path, "anna", "wachtwoord1")
    store = hosting.UserStore(path)
    assert "bob" not in store.users()
    time.sleep(0.01)
    hosting.add_user(path, "bob", "wachtwoord2")
    os.utime(path, (time.time() + 5, time.time() + 5))
    assert "bob" in store.users()


def test_create_users_for_workshop(tmp_path):
    path = str(tmp_path / "users.txt")
    created = hosting.create_users(path, 30)
    names = [name for name, _ in created]
    assert names[0] == "deelnemer01" and names[-1] == "deelnemer30"
    assert len({pw for _, pw in created}) == 30
    store = hosting.UserStore(path)
    name, password = created[4]
    assert store.authenticate(name, password)
    with open(path, encoding="utf-8") as fh:
        assert password not in fh.read()


def test_cli_create_users(tmp_path, capsys):
    path = str(tmp_path / "users.txt")
    assert hosting._cli(["create-users", path, "2", "--prefix", "ws"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "gebruikersnaam,wachtwoord"
    assert out[1].startswith("ws01,") and out[2].startswith("ws02,")


def test_login_throttle_locks_after_failures():
    throttle = hosting.LoginThrottle(max_failures=3, window_s=60, lockout_s=30)
    for _ in range(2):
        throttle.failure("Anna", now=100.0)
    assert throttle.seconds_locked("anna", now=100.0) == 0
    throttle.failure("anna", now=101.0)
    assert throttle.seconds_locked("anna", now=101.0) == 30
    assert throttle.seconds_locked("anna", now=132.0) == 0
    throttle.failure("bob", now=101.0)
    assert throttle.seconds_locked("bob", now=101.0) == 0


# ── Opslag per gebruiker ─────────────────────────────────────────────────────


def test_user_key_is_safe_and_unique():
    assert hosting.user_key("a.b") != hosting.user_key("a_b")
    for name in ("..", "../x", "/etc", "a/b"):
        key = hosting.user_key(name)
        assert "/" not in key and ".." not in key


def test_user_dirs_are_separate(hosted):
    a = hosting.projects_root("anna")
    b = hosting.projects_root("bob")
    assert a != b
    assert hosting.is_within(a, hosted.data_dir)
    assert not hosting.is_within(a, os.path.dirname(b))


def test_user_dir_unavailable_locally():
    hosting.set_config(hosting.HostingConfig())
    try:
        with pytest.raises(RuntimeError):
            hosting.user_dir("anna")
    finally:
        hosting.set_config(None)


def test_is_within_blocks_traversal_and_symlinks(tmp_path):
    root = tmp_path / "root"
    (root / "p").mkdir(parents=True)
    outside = tmp_path / "elders"
    outside.mkdir()
    (root / "link").symlink_to(outside)
    assert hosting.is_within(str(root / "p"), str(root))
    assert not hosting.is_within(str(root / "p" / ".." / ".." / "elders"), str(root))
    assert not hosting.is_within(str(root / "link"), str(root))
    assert not hosting.is_within(str(tmp_path / "root-anders"), str(root))


def test_new_project_dir_keeps_name_format(tmp_path):
    import datetime

    moment = datetime.datetime(2026, 12, 16, 10, 0, 0)
    first = hosting.new_project_dir(str(tmp_path), now=moment)
    assert os.path.basename(first) == "studentprognose20261216100000"
    os.makedirs(first)
    second = hosting.new_project_dir(str(tmp_path), now=moment)
    assert os.path.basename(second) == "studentprognose20261216100001"
    created = hosting.new_project_dir(str(tmp_path), now=moment, create=True)
    assert created == second and os.path.isdir(created)
    assert hosting.new_project_dir(str(tmp_path), now=moment, create=True).endswith("100002")


def test_list_projects_only_initialised(tmp_path):
    good = tmp_path / "studentprognose1"
    (good / "configuration").mkdir(parents=True)
    (good / "configuration" / "configuration.json").write_text("{}")
    (tmp_path / "leeg").mkdir()
    assert hosting.list_projects(str(tmp_path)) == [str(good)]


def test_json_settings_persist(tmp_path):
    path = str(tmp_path / "u" / "settings.json")
    settings = hosting.JsonSettings(path)
    assert settings.get("x") is None
    settings["x"] = {"a": 1}
    settings["y"] = True
    del settings["y"]
    again = hosting.JsonSettings(path)
    assert dict(again) == {"x": {"a": 1}}


def test_settings_are_per_user(hosted):
    hosting.settings_for("anna")["keuze"] = True
    assert hosting.settings_for("bob").get("keuze") is None
    assert hosting.settings_for("anna")["keuze"] is True


def test_delete_user_data(hosted):
    root = hosting.projects_root("anna")
    os.makedirs(os.path.join(root, "studentprognose1"))
    hosting.settings_for("anna")["x"] = 1
    hosting.projects_root("bob")
    hosting.delete_user_data("anna")
    assert not os.path.exists(hosting.user_dir("anna"))
    assert os.path.isdir(hosting.user_dir("bob"))
    assert hosting.settings_for("anna").get("x") is None


def _age(path, days):
    old = time.time() - days * 86400
    for dirpath, dirnames, filenames in os.walk(path):
        for name in dirnames + filenames:
            os.utime(os.path.join(dirpath, name), (old, old))
    os.utime(path, (old, old))


def test_cleanup_removes_only_expired_projects(hosted):
    root = hosting.projects_root("anna")
    old = os.path.join(root, "studentprognose1")
    fresh = os.path.join(root, "studentprognose2")
    active = os.path.join(root, "studentprognose3")
    for p in (old, fresh, active):
        os.makedirs(os.path.join(p, "data"))
        with open(os.path.join(p, "data", "f.csv"), "w") as fh:
            fh.write("x")
    _age(old, 10)
    _age(active, 10)

    removed = hosting.cleanup_expired(hosted.data_dir, 7, keep={active})
    assert removed == [old]
    assert os.path.isdir(fresh) and os.path.isdir(active)


def test_cleanup_removes_inactive_users_without_projects(hosted):
    hosting.settings_for("anna")["x"] = 1
    udir = hosting.user_dir("anna")
    hosting.projects_root("anna")
    _age(udir, 30)
    assert hosting.cleanup_expired(hosted.data_dir, 7) == [udir]
    assert not os.path.exists(udir)


def test_cleanup_without_data_dir_is_noop(tmp_path):
    assert hosting.cleanup_expired(str(tmp_path / "bestaat-niet"), 7) == []


# ── Veilig draaien van de CLI ────────────────────────────────────────────────


def test_subprocess_env_local_is_unchanged():
    base = {"PATH": "/bin", hosting.ENV_STORAGE_SECRET: "s"}
    assert hosting.subprocess_env(base, hosting.HostingConfig()) == base


def test_subprocess_env_hosted_drops_secrets_and_limits_threads(tmp_path):
    config = hosting.load_hosting_config(
        _hosted_env(tmp_path, **{hosting.ENV_THREADS_PER_RUN: "2"})
    )
    base = {"PATH": "/bin", hosting.ENV_STORAGE_SECRET: SECRET, "NICEGUI_STORAGE_PATH": "/d"}
    env = hosting.subprocess_env(base, config)
    assert env["PATH"] == "/bin"
    assert not any(k.startswith(hosting.ENV_PREFIX) for k in env)
    assert "NICEGUI_STORAGE_PATH" not in env
    assert env["OMP_NUM_THREADS"] == "2"
    assert env["STUDENTPROGNOSE_MAX_CPU"] == "2"


def test_config_paths_outside_project(tmp_path):
    project = str(tmp_path / "p")
    os.makedirs(project)
    config = {
        "paths": {
            "path_cumulative": "data/input/x.csv",
            "path_ratios": "",
            "path_raw_october": "../ander/oktober.xlsx",
            "path_individual": "/etc/passwd",
            "path_latest_cwf": os.path.join(project, "data", "y.xlsx"),
        }
    }
    outside = hosting.config_paths_outside(config, project)
    assert outside == [
        "path_raw_october: ../ander/oktober.xlsx",
        "path_individual: /etc/passwd",
    ]
    assert hosting.config_paths_outside({}, project) == []
    assert hosting.config_paths_outside({"paths": "geen dict"}, project) == []


def test_demo_cache_path(hosted):
    assert hosting.demo_cache_path().startswith(hosted.data_dir)
    assert hosting.demo_cache_path(hosting.HostingConfig()) is None


# ── Demodata in hostmodus ────────────────────────────────────────────────────


def _make_zip(path):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("telbestanden/telbestand_2024_06.csv", "a;b\n1;2\n")


def test_obtain_demo_data_downloads_once_into_cache(tmp_path, monkeypatch):
    from gui import demodata

    source = tmp_path / "bron.zip"
    _make_zip(source)
    calls = []

    def fake_download(url, dest, progress_cb=None, **_):
        calls.append(url)
        with open(source, "rb") as src, open(dest, "wb") as dst:
            dst.write(src.read())

    monkeypatch.setattr(demodata, "download_file", fake_download)
    cache = str(tmp_path / "cache" / "demo-data.zip")
    for i in range(3):
        files = demodata.obtain_demo_data(
            str(tmp_path / f"p{i}"), cache_path=cache, local_zip="", sha256=None
        )
        assert files == ["telbestanden/telbestand_2024_06.csv"]
    assert len(calls) == 1


def test_obtain_demo_data_rejects_unexpected_download(tmp_path, monkeypatch):
    """De demodata ligt vast op een controlesom: iets anders komt niet in de cache."""
    from gui import demodata

    monkeypatch.setattr(demodata, "download_file", lambda _url, dest, **_: _make_zip(dest))
    cache = tmp_path / "cache" / "demo-data.zip"
    with pytest.raises(zipfile.BadZipFile):
        demodata.obtain_demo_data(
            str(tmp_path / "p"), cache_path=str(cache), local_zip="", sha256="0" * 64
        )
    assert list(cache.parent.iterdir()) == []


def test_obtain_demo_data_replaces_damaged_cache(tmp_path, monkeypatch):
    from gui import demodata

    cache = tmp_path / "cache" / "demo-data.zip"
    cache.parent.mkdir()
    cache.write_bytes(b"half gedownload")
    monkeypatch.setattr(demodata, "download_file", lambda _url, dest, **_: _make_zip(dest))
    files = demodata.obtain_demo_data(
        str(tmp_path / "p"), cache_path=str(cache), local_zip="", sha256=None
    )
    assert files == ["telbestanden/telbestand_2024_06.csv"]


def test_obtain_demo_data_from_local_zip(tmp_path, monkeypatch):
    from gui import demodata

    source = tmp_path / "demo.zip"
    _make_zip(source)
    monkeypatch.setattr(
        demodata, "download_file", lambda *a, **k: pytest.fail("geen download verwacht")
    )
    files = demodata.obtain_demo_data(str(tmp_path / "p"), local_zip=str(source))
    assert files == ["telbestanden/telbestand_2024_06.csv"]


# ── Tijdslimiet en configuratie opslaan ──────────────────────────────────────


def test_run_timeout_only_hosted_and_configurable(tmp_path):
    assert hosting.load_hosting_config({}).run_timeout_minutes is None
    assert hosting.load_hosting_config(_hosted_env(tmp_path)).run_timeout_minutes == 30
    env = _hosted_env(tmp_path, **{hosting.ENV_RUN_TIMEOUT_MINUTES: "5"})
    assert hosting.load_hosting_config(env).run_timeout_minutes == 5
    env[hosting.ENV_RUN_TIMEOUT_MINUTES] = "0"
    with pytest.raises(hosting.HostingConfigError):
        hosting.load_hosting_config(env)


def test_hosted_config_with_path_outside_project_is_not_saved(hosted, tmp_path):
    from gui import config_io

    path = tmp_path / "project" / "configuration" / "configuration.json"
    path.parent.mkdir(parents=True)
    config_io.save_config(str(path), {"paths": {"path_cumulative": "data/x.csv"}})
    before = path.read_text(encoding="utf-8")
    with pytest.raises(PermissionError):
        config_io.save_config(str(path), {"paths": {"path_cumulative": "../../x.csv"}})
    assert path.read_text(encoding="utf-8") == before


def test_local_config_may_point_outside_project(tmp_path):
    from gui import config_io

    hosting.set_config(hosting.HostingConfig())
    try:
        path = tmp_path / "configuration.json"
        config_io.save_config(str(path), {"paths": {"path_cumulative": "/elders/x.csv"}})
        assert path.exists()
    finally:
        hosting.set_config(None)
