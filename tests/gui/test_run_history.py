"""Tests voor de rungeschiedenis-parsing en het menselijk leesbare label."""

from datetime import datetime

from gui.run_history import RunEntry, _parse_stamp


# ── _parse_stamp: mapnaam → timestamp ──────────────────────────────────────


def test_parse_stamp_valid():
    ts = _parse_stamp("studentprognose20260804153012")
    assert ts == datetime(2026, 8, 4, 15, 30, 12)


def test_parse_stamp_wrong_prefix():
    assert _parse_stamp("prognose20260804153012") is None


def test_parse_stamp_too_few_digits():
    assert _parse_stamp("studentprognose202608") is None


def test_parse_stamp_trailing_chars_rejected():
    # De regex is verankerd op het einde ($): extra tekens tellen niet.
    assert _parse_stamp("studentprognose20260804153012_kopie") is None


def test_parse_stamp_impossible_date():
    # 13e maand bestaat niet → strptime faalt → None.
    assert _parse_stamp("studentprognose20261304153012") is None


# ── RunEntry.label: Nederlandse datum + tijd ────────────────────


def test_label_is_a_dutch_date():
    entry = RunEntry(output_dir="/x", timestamp=datetime(2026, 1, 9, 9, 5), n_files=3)
    assert entry.label == "9 jan 2026, 09:05"
