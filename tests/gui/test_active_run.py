"""Tests voor gui.active_run — een run volgen, ook na het wegklikken van de pagina."""

import time

import pytest

from gui import active_run


@pytest.fixture(autouse=True)
def _clean():
    active_run.clear()
    yield
    active_run.clear()


def _run(**extra):
    return active_run.register(
        active_run.ActiveRun(owner="anna", project_dir="/p", stop=lambda: None, **extra)
    )


def test_moment_is_read_from_cli_output():
    assert active_run.moment_of("Predicting first-years: 2024-6...") == (2024, 6)
    assert active_run.moment_of("Klaar.") is None


def test_phase_never_goes_back():
    run = _run()
    assert run.phase_label == "Starten"
    markers = [marker for _label, _share, marker in active_run.PHASES]
    seen = []
    for marker in [markers[-1], markers[0]]:
        run.add_line(marker)
        seen.append(run.phase)
    assert seen[0] == seen[1] or seen[0] == -1


def test_run_is_personal_and_stays_after_it_ends():
    run = _run()
    assert active_run.busy("anna") is run
    assert active_run.busy("bob") is None
    run.finish("success")
    assert active_run.busy("anna") is None
    assert active_run.get("anna") is run


def test_labels_for_queue_and_benchmark():
    assert _run(state="waiting", position=2).phase_label == "In de wachtrij, plek 2"
    assert _run(is_prediction=False).phase_label == "Benchmark draait"


def test_absent_after_a_while():
    run = _run()
    assert not run.absent
    run.last_seen = time.time() - active_run.ABSENT_AFTER_S - 1
    assert run.absent
