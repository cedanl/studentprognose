"""Tests voor het feedbackformulier (#360) en de instellingskiezer (#322)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from gui import feedback, hosting
from gui.pages.config_page import _institution_choice

ROOT = Path(__file__).resolve().parents[2]
OWN_FORM = "https://docs.google.com/forms/d/e/abc/viewform"


def _hosted(tmp_path):
    return {
        hosting.ENV_MODE: "hosted",
        hosting.ENV_DATA_DIR: str(tmp_path),
        hosting.ENV_STORAGE_SECRET: "x" * 40,
    }


@pytest.mark.parametrize("mode", ["local", "hosted"])
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, feedback.DEFAULT_FORM_URL),
        ("  ", feedback.DEFAULT_FORM_URL),
        (OWN_FORM, OWN_FORM),
        ("off", None),
        (" OFF ", None),
    ],
)
def test_form_url_works_in_both_modes(tmp_path, mode, value, expected):
    env = _hosted(tmp_path) if mode == "hosted" else {}
    if value is not None:
        env[hosting.ENV_FEEDBACK_URL] = value
    assert hosting.load_hosting_config(env).feedback_url == expected


@pytest.mark.parametrize(
    ("value", "fragment"),
    [
        ("http://example.org/form", "https-link"),
        ("javascript:alert(1)", "https-link"),
        ("forms.office.com/r/abc", "https-link"),
        ("https://", "https-link"),
        ("https://[kapot", "https-link"),
        ("https://example.org/a b", "https-link"),
        ("https://forms.cloud.microsoft/Pages/DesignPageV2.aspx?id=abc", "bewerkt"),
        ("https://docs.google.com/forms/d/abc/edit", "bewerkt"),
    ],
)
def test_invalid_form_url_refuses_to_start(value, fragment):
    with pytest.raises(hosting.HostingConfigError, match=fragment) as exc:
        hosting.load_hosting_config({hosting.ENV_FEEDBACK_URL: value})
    assert hosting.ENV_FEEDBACK_URL in str(exc.value)


def test_default_form_is_the_link_for_respondents():
    assert feedback.parse_form_url(feedback.DEFAULT_FORM_URL) == feedback.DEFAULT_FORM_URL
    assert "ResponsePage" in feedback.DEFAULT_FORM_URL


def test_embed_url_per_service():
    assert feedback.embed_url(feedback.DEFAULT_FORM_URL) == feedback.DEFAULT_FORM_URL + "&embed=true"
    assert feedback.embed_url("https://forms.office.com/r/abc") == "https://forms.office.com/r/abc?embed=true"
    assert feedback.embed_url(OWN_FORM + "?embedded=true") == OWN_FORM + "?embedded=true"
    assert feedback.embed_url("https://example.org/f?a=1") == "https://example.org/f?a=1"


# Eigen proces: de simulatie zet de globale NiceGUI-app terug (zie test_output_page).
_PAGE_SCRIPT = '''
import asyncio, os, sys
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

def feedback_buttons(user):
    return [b for b in user.client.elements.values()
            if isinstance(b, ui.button) and "Feedback geven" in b.props.get("aria-label", "")]

async def main(expected):
    async with user_simulation(main_file=os.path.join(sys.argv[1], "gui", "app.py")) as user:
        await user.open("/")
        if expected == "off":
            assert not feedback_buttons(user)
            await user.should_not_see("Feedback")
            assert (await user.http_client.get("/feedback")).status_code == 404
            return
        # Ook zonder project te openen: via de ronde knop en via het menu.
        for route in ("/", "/wizard", "/methodologie"):
            await user.open(route)
            [button] = feedback_buttons(user)
            # Eigen tabblad: je raakt niet kwijt waar je mee bezig was.
            assert (button.props["href"], button.props["target"]) == ("/feedback", "_blank")
        await user.should_see("Feedback")
        await user.open("/feedback")
        assert not feedback_buttons(user)
        await user.should_see("Zie je geen formulier?")
        frames = [e.content for e in user.client.elements.values()
                  if isinstance(e, ui.html) and "<iframe" in e.content]
        assert len(frames) == 1 and expected in frames[0]
        assert "no-referrer" in frames[0]
        link = [b for b in user.client.elements.values()
                if isinstance(b, ui.button) and b.props.get("target") == "_blank"]
        assert len(link) == 1 and link[0].props["href"] == sys.argv[3]

asyncio.run(main(sys.argv[2]))
'''


@pytest.mark.parametrize("mode", ["local", "hosted"])
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", "forms.cloud.microsoft"),
        (OWN_FORM + "?a=1&b=2", OWN_FORM + "?a=1&amp;b=2&amp;embedded=true"),
        ("off", "off"),
    ],
)
def test_feedback_page(tmp_path, mode, value, expected):
    env = {k: v for k, v in os.environ.items() if not k.startswith(hosting.ENV_PREFIX)}
    env |= {"HOME": str(tmp_path), "PYTHONPATH": str(ROOT), hosting.ENV_FEEDBACK_URL: value}
    if mode == "hosted":
        env |= {**_hosted(tmp_path / "data"), hosting.ENV_SECURE_COOKIE: "false"}
    result = subprocess.run(
        [sys.executable, "-c", _PAGE_SCRIPT, str(ROOT), expected, value or feedback.DEFAULT_FORM_URL],
        capture_output=True, text=True, timeout=120, env=env, cwd=tmp_path,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_institution_choice_single_code():
    assert _institution_choice("21PK") == ["21PK"]
    assert _institution_choice(" 28DN ") == ["28DN"]


def test_institution_choice_empty():
    assert _institution_choice(None) == []
    assert _institution_choice("") == []


def test_separator_name_is_readable():
    from gui.pages.config_page import _separator_name

    assert _separator_name(",") == "komma"
    assert _separator_name(";") == "puntkomma"
    assert _separator_name("#") == "'#'"
