"""Tests voor foutmeldingen naar GlitchTip met toestemming (issue #336)."""

from __future__ import annotations

import io
import json
import os
import sys
import time

import pytest

from studentprognose import error_reporting as er
from studentprognose.main import _report_crash, main

DSN = "https://abc123@glitchtip.example.org/7"
#: De echte DSN uit de code, vastgelegd vóór de fixture hem vervangt.
REAL_DSN = er.DSN


@pytest.fixture(autouse=True)
def _test_dsn(monkeypatch):
    """Nooit naar de echte GlitchTip: alle tests gebruiken een test-DSN."""
    monkeypatch.setattr(er, "DSN", DSN)


def _write_config(tmp_path, consent=None, extra=None):
    path = tmp_path / "configuration.json"
    cfg = {"runtime": {"cpu_count": None}, "error_reporting": {"consent": consent}}
    if extra:
        cfg.update(extra)
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return str(path)


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, endpoint, body, timeout):
        self.calls.append((endpoint, json.loads(body)))


def _crash_on_sample_file(secret: str) -> BaseException:
    """Veroorzaak een realistische fout met data in lokale variabelen en de melding."""
    student_row = {"Studentnummer": secret, "Opleiding": "B Geneeskunde"}  # noqa: F841
    data_path = f"/home/jdevries/Documents/{secret}/aanmeldingen.csv"
    try:
        raise KeyError(f"kolom '{secret}' ontbreekt in {data_path} (rij 123456)")
    except KeyError as exc:
        return exc


# ─── Toestemming ───────────────────────────────────────────────────────────


def test_consent_defaults_to_none_in_bundled_config():
    from studentprognose.config import load_defaults

    assert er.consent_from_config(load_defaults()) is None


def test_bundled_dsn_points_to_ceda_glitchtip():
    endpoint = er.parse_dsn(REAL_DSN)
    assert endpoint is not None
    assert endpoint.store_url.startswith("https://glitchtip.")
    assert endpoint.store_url.endswith(".sdp.surf.nl/api/1/store/")


def test_dsn_not_in_bundled_config():
    # Anders kopieert `init` hem naar elk project en bereikt een nieuw adres
    # bestaande projecten nooit.
    from studentprognose.config import load_defaults

    assert "dsn" not in load_defaults()["error_reporting"]


def test_event_contains_no_ip_address():
    event = er.build_event(_crash_on_sample_file("geheim"), component="cli")
    assert "ip_address" not in json.dumps(event)
    assert event["user"] == {}


@pytest.mark.parametrize("value", [None, "ja", 1, "true"])
def test_non_bool_consent_counts_as_not_given(value):
    assert er.consent_from_config({"error_reporting": {"consent": value}}) is None


def test_save_consent_changes_only_that_key(tmp_path):
    path = _write_config(tmp_path, extra={"numerus_fixus": {"123": 50}})
    er.save_consent(path, True)
    saved = json.loads(open(path, encoding="utf-8").read())
    assert saved["error_reporting"] == {"consent": True}
    assert saved["numerus_fixus"] == {"123": 50}
    er.save_consent(path, False)
    assert er.read_consent(path) is False


def test_save_consent_adds_block_to_old_config(tmp_path):
    path = tmp_path / "configuration.json"
    path.write_text('{"runtime": {}}', encoding="utf-8")
    er.save_consent(str(path), True)
    assert er.read_consent(str(path)) is True


class _Tty(io.StringIO):
    def isatty(self):
        return True


def test_ask_saves_yes(tmp_path, monkeypatch):
    monkeypatch.delenv("CI", raising=False)
    path = _write_config(tmp_path)
    out = []
    choice = er.maybe_ask_consent(
        path, input_fn=lambda _p: "j", print_fn=out.append, stdin=_Tty()
    )
    assert choice is True
    assert er.read_consent(path) is True
    # De uitleg noemt wat wel en niet wordt verstuurd.
    assert "Wat wordt verstuurd" in out[0] and "Wat níet" in out[0]


@pytest.mark.parametrize("answer", ["", "n", "nee", "misschien"])
def test_ask_defaults_to_no(tmp_path, monkeypatch, answer):
    monkeypatch.delenv("CI", raising=False)
    path = _write_config(tmp_path)
    choice = er.maybe_ask_consent(
        path, input_fn=lambda _p: answer, print_fn=lambda *_: None, stdin=_Tty()
    )
    assert choice is False
    assert er.read_consent(path) is False


def test_ask_aborted_saves_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv("CI", raising=False)
    path = _write_config(tmp_path)

    def _abort(_p):
        raise KeyboardInterrupt

    assert er.maybe_ask_consent(path, input_fn=_abort, print_fn=lambda *_: None, stdin=_Tty()) is None
    assert er.read_consent(path) is None


def _must_not_ask(_prompt):
    raise AssertionError("er mag niets gevraagd worden")


def test_never_asks_without_tty(tmp_path):
    path = _write_config(tmp_path)
    stdin = io.StringIO()  # isatty() is False: script, notebook, GUI-subprocess
    assert er.maybe_ask_consent(path, input_fn=_must_not_ask, stdin=stdin) is None
    assert er.read_consent(path) is None


def test_never_asks_with_yes(tmp_path, monkeypatch):
    monkeypatch.delenv("CI", raising=False)
    path = _write_config(tmp_path)
    assert er.maybe_ask_consent(path, yes=True, input_fn=_must_not_ask, stdin=_Tty()) is None


def test_never_asks_in_ci(tmp_path, monkeypatch):
    monkeypatch.setenv("CI", "true")
    path = _write_config(tmp_path)
    assert er.maybe_ask_consent(path, input_fn=_must_not_ask, stdin=_Tty()) is None


def test_never_asks_twice(tmp_path, monkeypatch):
    monkeypatch.delenv("CI", raising=False)
    path = _write_config(tmp_path, consent=False)
    assert er.maybe_ask_consent(path, input_fn=_must_not_ask, stdin=_Tty()) is False


def test_never_asks_without_project(tmp_path):
    missing = str(tmp_path / "bestaat-niet.json")
    assert er.maybe_ask_consent(missing, input_fn=_must_not_ask, stdin=_Tty()) is None


# ─── Verzenden: alleen met toestemming ─────────────────────────────────────


@pytest.mark.parametrize("consent", [None, False])
def test_nothing_sent_without_consent(tmp_path, consent):
    path = _write_config(tmp_path, consent=consent)
    rec = _Recorder()
    assert er.report_exception(ValueError("x"), config_path=path, transport=rec) is False
    assert rec.calls == []


def test_nothing_sent_without_project_config(tmp_path):
    rec = _Recorder()
    missing = str(tmp_path / "bestaat-niet.json")
    assert er.report_exception(ValueError("x"), config_path=missing, transport=rec) is False
    assert rec.calls == []


def test_nothing_sent_without_dsn(tmp_path, monkeypatch):
    monkeypatch.setattr(er, "DSN", "")
    path = _write_config(tmp_path, consent=True)
    rec = _Recorder()
    assert er.report_exception(ValueError("x"), config_path=path, transport=rec) is False
    assert rec.calls == []


def test_sent_with_consent(tmp_path):
    path = _write_config(tmp_path, consent=True)
    rec = _Recorder()
    assert er.report_exception(ValueError("kapot"), config_path=path, transport=rec) is True
    endpoint, event = rec.calls[0]
    assert endpoint.store_url == "https://glitchtip.example.org/api/7/store/"
    assert endpoint.public_key == "abc123"
    assert event["exception"]["values"][-1]["type"] == "ValueError"
    assert event["release"].startswith("studentprognose@")
    assert event["tags"] == {"component": "cli"}


def test_component_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv(er.COMPONENT_ENV, "gui")
    path = _write_config(tmp_path, consent=True)
    rec = _Recorder()
    er.report_exception(ValueError("x"), config_path=path, transport=rec)
    assert rec.calls[0][1]["tags"] == {"component": "gui"}


# ─── Privacy ───────────────────────────────────────────────────────────────


def test_event_contains_no_personal_or_input_data(tmp_path):
    secret = "S9876543-geheim"
    exc = _crash_on_sample_file(secret)
    path = _write_config(tmp_path, consent=True)
    rec = _Recorder()
    er.report_exception(exc, config_path=path, transport=rec)
    raw = json.dumps(rec.calls[0][1])

    assert secret not in raw
    assert "9876543" not in raw
    assert "123456" not in raw
    assert "jdevries" not in raw
    assert "Geneeskunde" not in raw
    assert "/home/" not in raw
    assert os.path.expanduser("~") not in raw
    assert "Studentnummer" not in raw  # lokale variabelen gaan niet mee
    for key in ("vars", "context_line", "pre_context", "post_context", "abs_path"):
        assert key not in raw
    event = rec.calls[0][1]
    assert event["server_name"] == "" and event["user"] == {} and event["modules"] == {}
    # Wel bruikbaar voor ons: type, opgeschoonde melding, plek in de code.
    value = event["exception"]["values"][-1]
    assert value["type"] == "KeyError"
    assert "<waarde>" in value["value"]
    frame = value["stacktrace"]["frames"][-1]
    assert frame["function"] == "_crash_on_sample_file"
    assert not frame["filename"].startswith("/")


@pytest.mark.parametrize(
    "text, leaked",
    [
        ("kan /home/piet/data/x.csv niet lezen", "piet"),
        (r"kan C:\Users\piet\x.csv niet lezen", "piet"),
        ("onbekende opleiding 'B Rechten'", "Rechten"),
        ('kolom "Studentnummer" ontbreekt', "Studentnummer"),
        ("mail naar a.b@uni.nl", "uni.nl"),
        ("waarde 2024123 ongeldig", "2024123"),
    ],
)
def test_scrub_text_removes_data(text, leaked):
    assert leaked not in er.scrub_text(text)


def test_scrub_text_keeps_template_and_truncates():
    assert er.scrub_text("cannot convert float NaN to integer") == "cannot convert float NaN to integer"
    assert len(er.scrub_text("x " * 1000)) <= 300


@pytest.mark.parametrize(
    "path, expected, in_app",
    [
        ("/home/piet/.venv/lib/python3.12/site-packages/pandas/core/frame.py", "pandas/core/frame.py", False),
        ("/home/piet/repo/src/studentprognose/main.py", "studentprognose/main.py", True),
        ("/home/piet/repo/gui/pages/run.py", "gui/pages/run.py", True),
        (r"C:\Users\piet\venv\Lib\site-packages\studentprognose\cli.py", "studentprognose/cli.py", True),
        ("/home/piet/notebook.py", "notebook.py", False),
    ],
)
def test_safe_filename(path, expected, in_app):
    assert er.safe_filename(path) == (expected, in_app)


# ─── Robuustheid ───────────────────────────────────────────────────────────


def test_unreachable_server_does_not_delay_or_raise(tmp_path):
    path = _write_config(tmp_path, consent=True)

    def _hanging(endpoint, body, timeout):
        time.sleep(10)

    start = time.monotonic()
    assert er.report_exception(ValueError("x"), config_path=path, transport=_hanging, timeout=0.5) is False
    assert time.monotonic() - start < 2.0


def test_failing_transport_is_swallowed(tmp_path):
    path = _write_config(tmp_path, consent=True)

    def _boom(endpoint, body, timeout):
        raise OSError("geen netwerk")

    assert er.report_exception(ValueError("x"), config_path=path, transport=_boom) is False


def test_real_http_to_closed_port_is_fast(tmp_path):
    path = _write_config(tmp_path, consent=True)
    start = time.monotonic()
    assert (
        er.report_exception(ValueError("x"), config_path=path, dsn="http://k@127.0.0.1:9/1")
        is False
    )
    assert time.monotonic() - start < 2.5


@pytest.mark.parametrize(
    "dsn",
    ["", None, "niet-een-dsn", "https://glitchtip.example.org/7", "https://k@host/abc", "ftp://k@host/1"],
)
def test_invalid_dsn(dsn):
    assert er.parse_dsn(dsn) is None


def test_dsn_with_path_prefix():
    ep = er.parse_dsn("https://key@host.example:8443/glitch/12")
    assert ep.store_url == "https://host.example:8443/glitch/api/12/store/"


# ─── CLI ───────────────────────────────────────────────────────────────────


def test_flag_aan_and_uit_store_choice(tmp_path, capsys):
    path = _write_config(tmp_path)
    main(["studentprognose", "--foutmeldingen", "aan", "-c", path])
    assert er.read_consent(path) is True
    assert "staat aan" in capsys.readouterr().out
    main(["studentprognose", "--foutmeldingen", "uit", "-c", path])
    assert er.read_consent(path) is False


def test_flag_status(tmp_path, capsys):
    path = _write_config(tmp_path)
    main(["studentprognose", "--foutmeldingen", "status", "-c", path])
    out = capsys.readouterr().out
    assert "nog niet gekozen" in out and "glitchtip.example.org" in out
    assert er.read_consent(path) is None


def test_flag_without_project_exits_1(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["studentprognose", "--foutmeldingen", "aan", "-c", str(tmp_path / "x.json")])
    assert exc.value.code == 1


def test_report_crash_uses_config_from_argv(tmp_path, monkeypatch, capsys):
    path = _write_config(tmp_path, consent=True)
    rec = _Recorder()
    real = er.report_exception
    monkeypatch.setattr(
        er, "report_exception", lambda exc, **kw: real(exc, transport=rec, **kw)
    )
    _report_crash(RuntimeError("x"), ["studentprognose", "-c", path])
    assert len(rec.calls) == 1
    assert "foutmelding (zonder data)" in capsys.readouterr().err


def test_cli_reports_and_reraises(tmp_path, monkeypatch):
    import studentprognose.main as m

    calls = []
    monkeypatch.setattr(m, "main", lambda argv: (_ for _ in ()).throw(RuntimeError("boem")))
    monkeypatch.setattr(m, "_report_crash", lambda exc, argv: calls.append(type(exc).__name__))
    monkeypatch.setattr(sys, "argv", ["studentprognose"])
    with pytest.raises(RuntimeError):
        m.cli()
    assert calls == ["RuntimeError"]


def test_cli_does_not_report_system_exit(monkeypatch):
    import studentprognose.main as m

    calls = []
    monkeypatch.setattr(m, "main", lambda argv: sys.exit(1))
    monkeypatch.setattr(m, "_report_crash", lambda exc, argv: calls.append(exc))
    monkeypatch.setattr(sys, "argv", ["studentprognose"])
    with pytest.raises(SystemExit) as exc:
        m.cli()
    assert exc.value.code == 1
    assert calls == []
