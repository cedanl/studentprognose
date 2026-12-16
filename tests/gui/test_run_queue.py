"""Tests voor gui.run_queue — maximum aantal runs tegelijk (issue #350)."""

import asyncio

import pytest

from gui.run_queue import RunQueue, UserBusyError


def _run(coro):
    return asyncio.run(coro)


def test_runs_start_directly_while_there_is_room():
    async def scenario():
        queue = RunQueue(2)
        assert await queue.acquire("anna")
        assert await queue.acquire("bob")
        assert queue.running_count == 2
        queue.release("anna")
        assert queue.running_count == 1

    _run(scenario())


def test_unlimited_queue_never_waits():
    async def scenario():
        queue = RunQueue(None)
        for name in ("a", "b", "c", "d"):
            assert await queue.acquire(name)
        assert queue.running_count == 4

    _run(scenario())


def test_one_run_per_user():
    async def scenario():
        queue = RunQueue(5)
        assert await queue.acquire("anna")
        with pytest.raises(UserBusyError):
            await queue.acquire("anna")
        queue.release("anna")
        assert await queue.acquire("anna")

    _run(scenario())


def test_waiting_runs_start_in_order_and_see_their_position():
    async def scenario():
        queue = RunQueue(1)
        assert await queue.acquire("anna")
        positions = {"bob": [], "carla": []}
        started: list[str] = []

        async def wait(name):
            ok = await queue.acquire(name, on_position=positions[name].append)
            started.append(name)
            return ok

        bob = asyncio.create_task(wait("bob"))
        await asyncio.sleep(0)
        carla = asyncio.create_task(wait("carla"))
        await asyncio.sleep(0)
        assert queue.position("bob") == 1 and queue.position("carla") == 2
        assert queue.is_busy("carla")

        queue.release("anna")
        assert await bob
        assert started == ["bob"]
        # Carla schuift op naar plek 1.
        assert positions["carla"][-1] == 1

        queue.release("bob")
        assert await carla
        assert started == ["bob", "carla"]
        assert positions["bob"][0] == 1
        queue.release("carla")
        assert queue.running_count == 0 and queue.waiting_count == 0

    _run(scenario())


def test_cancel_while_waiting_frees_the_spot_in_line():
    async def scenario():
        queue = RunQueue(1)
        assert await queue.acquire("anna")
        cancel = asyncio.Event()
        bob = asyncio.create_task(queue.acquire("bob", cancel=cancel))
        carla = asyncio.create_task(queue.acquire("carla"))
        await asyncio.sleep(0)
        assert queue.position("carla") == 2

        cancel.set()
        assert await bob is False
        assert queue.position("carla") == 1
        assert not queue.is_busy("bob")

        queue.release("anna")
        assert await carla
        assert queue.running_count == 1

    _run(scenario())


def test_task_cancelled_while_waiting_leaves_no_trace():
    async def scenario():
        queue = RunQueue(1)
        assert await queue.acquire("anna")
        bob = asyncio.create_task(queue.acquire("bob"))
        await asyncio.sleep(0)
        bob.cancel()
        with pytest.raises(asyncio.CancelledError):
            await bob
        assert queue.waiting_count == 0
        queue.release("anna")
        assert queue.running_count == 0

    _run(scenario())


def test_broken_position_callback_does_not_break_queue():
    async def scenario():
        queue = RunQueue(1)
        assert await queue.acquire("anna")

        def broken(_n):
            raise RuntimeError("UI weg")

        bob = asyncio.create_task(queue.acquire("bob", on_position=broken))
        await asyncio.sleep(0)
        queue.release("anna")
        assert await bob

    _run(scenario())
