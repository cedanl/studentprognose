"""Tests voor gui.demo — het kant-en-klare exemplaar van de demo."""

import types

import pytest

from gui import demo


@pytest.fixture
def hosted(tmp_path, monkeypatch):
    config = types.SimpleNamespace(hosted=True, data_dir=str(tmp_path))
    monkeypatch.setattr(demo.hosting, "get_config", lambda: config)
    monkeypatch.setattr(demo, "_READY_PATH", None)
    return config


def test_local_has_no_ready_copy(hosted):
    hosted.hosted = False
    assert demo.ready_path() is None
    assert not demo.is_ready()
    with pytest.raises(FileNotFoundError):
        demo.copy_to("/nergens")


def test_everyone_gets_their_own_copy(hosted, tmp_path):
    ready = demo.ready_path()
    assert not demo.is_ready()
    (tmp_path / "x").mkdir()
    import os

    os.makedirs(ready)
    with open(os.path.join(ready, "a.txt"), "w") as fh:
        fh.write("demo")
    assert demo.is_ready()
    demo.copy_to(str(tmp_path / "een"))
    (tmp_path / "een" / "a.txt").write_text("gewijzigd")
    demo.copy_to(str(tmp_path / "twee"))
    assert (tmp_path / "twee" / "a.txt").read_text() == "demo"


def test_raw_files_are_shared_but_an_upload_stays_private(hosted, tmp_path):
    from pathlib import Path

    from gui.data_upload import safe_telbestand_name, save_and_validate_telbestand

    raw = Path(demo.ready_path()) / "data" / "input_raw" / "telbestanden"
    raw.mkdir(parents=True)
    name = safe_telbestand_name("telbestand_sl_20240311_v10_2024.csv")
    (raw / name).write_bytes(b"demo")
    demo.copy_to(str(tmp_path / "een"))
    demo.copy_to(str(tmp_path / "twee"))
    one, two = (
        tmp_path / who / "data" / "input_raw" / "telbestanden" / name for who in ("een", "twee")
    )
    assert one.samefile(raw / name)
    save_and_validate_telbestand(str(tmp_path / "een"), name, b"eigen")
    assert one.read_bytes() == b"eigen"
    assert two.read_bytes() == (raw / name).read_bytes() == b"demo"
    two.unlink()
    assert (raw / name).exists()


def test_a_fresh_copy_is_not_cleaned_up_as_old(hosted, tmp_path):
    import os
    from pathlib import Path

    from gui import hosting

    ready = Path(demo.ready_path())
    ready.mkdir(parents=True)
    os.utime(ready, (0, 0))
    project = tmp_path / "users" / "iemand" / "projects" / "demo"
    demo.copy_to(str(project))
    assert hosting.cleanup_expired(str(tmp_path), 7) == []
    assert project.is_dir()


def test_without_hard_links_the_demo_is_copied(hosted, tmp_path, monkeypatch):
    from pathlib import Path

    def _refuse(*_args):
        raise OSError("geen harde links")

    monkeypatch.setattr(demo.os, "link", _refuse)
    raw = Path(demo.ready_path()) / "data" / "input_raw"
    raw.mkdir(parents=True)
    (raw / "oktober_bestand.xlsx").write_bytes(b"demo")
    demo.copy_to(str(tmp_path / "een"))
    assert (tmp_path / "een" / "data" / "input_raw" / "oktober_bestand.xlsx").read_bytes() == b"demo"


def test_new_settings_need_a_new_copy(hosted, monkeypatch):
    before = demo._fingerprint()
    monkeypatch.setattr(demo, "DEMO_ARGS", [*demo.DEMO_ARGS, "--extra"])
    assert demo._fingerprint() != before


def test_demo_args_are_valid_for_the_cli():
    from studentprognose.cli import parse_args

    parsed = parse_args(["studentprognose", *demo.DEMO_ARGS])
    assert parsed.weeks == list(demo.DEMO_WEEKS)
