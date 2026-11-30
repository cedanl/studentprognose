"""Tests voor `studentprognose init` — vervolgstappen na de demodata-download."""

import os

from studentprognose import init


def _touch_individual(cwd):
    raw = cwd / "data" / "input_raw"
    raw.mkdir(parents=True)
    (raw / "individuele_aanmelddata.csv").write_text("Sleutel\n1")


def test_demo_next_steps_with_individual_data_starts_with_cwf(tmp_path):
    _touch_individual(tmp_path)

    text = init._demo_next_steps(str(tmp_path))

    # Eerste commando is de standaard (CWF), zonder -d; de andere sporen als alternatief.
    assert "studentprognose -y 2024 -w 6" in text
    assert "CWF" in text
    assert "-d b" in text
    assert "geen individuele aanmelddata" not in text


def test_demo_next_steps_without_individual_data_offers_cwf_and_cumulative(tmp_path):
    (tmp_path / "data" / "input_raw").mkdir(parents=True)

    text = init._demo_next_steps(str(tmp_path))

    assert "studentprognose -y 2024 -w 6" in text
    assert "-d c" in text
    assert "geen individuele aanmelddata" in text


def test_run_init_prints_cwf_steps_after_full_demo_download(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(init, "_ask_demo", lambda: True)

    def fake_download(cwd):
        with open(
            os.path.join(cwd, "data", "input_raw", "individuele_aanmelddata.csv"), "w"
        ) as f:
            f.write("Sleutel\n1")
        return True

    monkeypatch.setattr(init, "_download_demo", fake_download)

    init.run_init()

    out = capsys.readouterr().out
    assert "studentprognose -y 2024 -w 6" in out
    assert "CWF-model (standaard)" in out


def test_run_init_without_demo_shows_own_data_steps(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(init, "_ask_demo", lambda: False)

    init.run_init()

    out = capsys.readouterr().out
    assert "Volgende stappen" in out
    assert "Demodata staat in" not in out
    # Oktobertelling is basisinput (CWF); zonder oktobertelling wijst de hint naar -d i.
    assert "oktober_bestand.xlsx" in out
    assert "geen oktobertelling nodig" in out
    assert "-d i" in out
