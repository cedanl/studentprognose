"""Tests voor taken die wachten tot de browser verbonden is (GlitchTip-issue 12)."""

import asyncio
import contextlib
from types import SimpleNamespace

import pytest

from gui.components import connection


class _FakeClient(contextlib.AbstractContextManager):
    """Minimale client: alleen verbinden, verbreken en handlers bijhouden."""

    def __init__(self):
        self.has_socket_connection = False
        self.handlers = []

    def __exit__(self, *_):
        return None

    def on_connect(self, handler):
        self.handlers.append(handler)

    async def connect(self):
        self.has_socket_connection = True
        await asyncio.gather(*(h() for h in self.handlers))


@pytest.fixture
def client(monkeypatch):
    fake = _FakeClient()
    monkeypatch.setattr(
        connection, "ui", SimpleNamespace(context=SimpleNamespace(client=fake))
    )
    return fake


def test_page_that_never_connects_does_nothing(client):
    calls = []
    connection.run_once_connected(lambda: calls.append(1), delay=0)
    assert calls == []


def test_runs_once_even_after_reconnect(client):
    calls = []
    connection.run_once_connected(lambda: calls.append(1), delay=0)

    async def scenario():
        await client.connect()
        await client.connect()

    asyncio.run(scenario())
    assert calls == [1]


def test_lost_connection_is_skipped_and_retried(client):
    calls = []
    connection.run_once_connected(lambda: calls.append(1), delay=0.02)

    async def scenario():
        task = asyncio.create_task(client.connect())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        client.has_socket_connection = False  # weg vóór de uitvoering
        await task
        assert calls == []
        await client.connect()

    asyncio.run(scenario())
    assert calls == [1]


def test_async_callback_is_awaited(client):
    calls = []

    async def callback():
        await asyncio.sleep(0)
        calls.append(1)

    connection.run_once_connected(callback, delay=0)
    asyncio.run(client.connect())
    assert calls == [1]
