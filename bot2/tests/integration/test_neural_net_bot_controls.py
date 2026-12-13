"""Integration tests of a live NeuralNetBot: where it shoots, how often it sends.

Drives a live room through the existing bot runner (WebSocketBotClient and
NeuralNetBotRunner) with a stub model in place of a trained one.
"""

import asyncio
import time
from collections import Counter
from typing import Any

import numpy as np
import pytest

from bot.bots.neural_net_bot import NeuralNetBotRunner
from bot.client import ClientMode, GameClient
from bot.controls import Controls, Move, Shoot
from bot.models import GameState
from bot.service.websocket_bot import WebSocketBotClient, WebSocketBotClientConfig
from tests.conftest import requires_server, unique_room_name

HOLD_SECONDS = 0.5
"""How long the stub model holds shoot before releasing."""

WINDOW_SECONDS = 0.5
"""How long after the release the bot must own a moving arrow."""


RATE_SECONDS = 5.0
"""How long the bots' input messages are counted."""

MAX_MESSAGES_PER_SECOND = 60.0
"""Most input messages a bot may send: 12.5 decisions a second with at most
4 events each is 50, plus headroom."""


class HoldThenReleaseModel:
    """Holds shoot at one aim bucket for HOLD_SECONDS, then releases it."""

    def __init__(self, aim: int) -> None:
        self.aim = aim
        self.started_at: float | None = None
        self.released_at: float | None = None

    def predict(
        self, observation: np.ndarray, *, deterministic: bool = False
    ) -> tuple[np.ndarray, Any]:
        now = time.monotonic()
        if self.started_at is None:
            self.started_at = now
        holding = now - self.started_at < HOLD_SECONDS
        if not holding and self.released_at is None:
            self.released_at = now
        return np.array(
            Controls(
                shoot=Shoot.HOLD if holding else Shoot.RELEASE, aim=self.aim
            ).to_action()
        ), None


class HoldDirectionModel:
    """Always holds one move direction, which is re-sent on every decision."""

    def predict(
        self, observation: np.ndarray, *, deterministic: bool = False
    ) -> tuple[np.ndarray, Any]:
        return np.array(Controls(move=Move.RIGHT).to_action()), None


class RecordingRunner(NeuralNetBotRunner):
    """A NeuralNetBotRunner that keeps every state it was given, with a time."""

    def __init__(self, model: HoldThenReleaseModel) -> None:
        super().__init__(model=model)
        self.states: list[tuple[float, GameState]] = []

    async def on_game_state(self, state: GameState) -> None:
        self.states.append((time.monotonic(), state))
        await super().on_game_state(state)


async def _shoot_and_watch(server_url: str, aim: int) -> list[float]:
    """Run one hold-and-release and return the x velocities of the bot's arrows
    seen within WINDOW_SECONDS of the release."""
    ws_url = server_url.replace("http://", "ws://") + "/ws"
    model = HoldThenReleaseModel(aim)
    runner = RecordingRunner(model)

    host = GameClient(http_url=server_url, mode=ClientMode.REST)
    async with host:
        created = await host.create_game(
            player_name="Host",
            room_name=unique_room_name("NNBotControls"),
            map_type="default",
        )
        assert created.room_code is not None

        bot_client = WebSocketBotClient(
            runner=runner,
            config=WebSocketBotClientConfig(
                http_url=server_url, ws_url=ws_url, player_name="ControlsBot"
            ),
        )
        await bot_client.start(created.room_code, created.room_password)
        try:
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if (
                    model.released_at is not None
                    and time.monotonic() > model.released_at + WINDOW_SECONDS
                ):
                    break
                await asyncio.sleep(0.02)
            bot_id = bot_client.player_id
        finally:
            await bot_client.stop()

    assert model.released_at is not None, "the bot never released its shot"
    assert bot_id is not None
    return [
        arrow.dx
        for seen_at, state in runner.states
        if model.released_at <= seen_at <= model.released_at + WINDOW_SECONDS
        for arrow in state.arrows.values()
        if arrow.owner_id == bot_id
    ]


def _count_input_messages(monkeypatch: pytest.MonkeyPatch) -> Counter[str | None]:
    """Count every input message GameClients send, by player ID."""
    sent: Counter[str | None] = Counter()

    def count_calls(name: str) -> None:
        send = getattr(GameClient, name)

        async def counted(self: GameClient, *args: Any) -> None:
            sent[self.player_id] += 1
            await send(self, *args)

        monkeypatch.setattr(GameClient, name, counted)

    for name in ("send_keyboard_input", "send_mouse_input", "send_direction"):
        count_calls(name)
    return sent


async def _measure_send_rates(
    server_url: str, sent: Counter[str | None]
) -> list[float]:
    """Run two bots that hold a direction in one live room and return the input
    messages per second each sent over RATE_SECONDS."""
    ws_url = server_url.replace("http://", "ws://") + "/ws"
    host = GameClient(http_url=server_url, mode=ClientMode.REST)
    async with host:
        created = await host.create_game(
            player_name="Host",
            room_name=unique_room_name("NNBotRate"),
            map_type="default",
        )
        assert created.room_code is not None

        bot_clients = [
            WebSocketBotClient(
                runner=NeuralNetBotRunner(model=HoldDirectionModel()),
                config=WebSocketBotClientConfig(
                    http_url=server_url, ws_url=ws_url, player_name=f"RateBot{i}"
                ),
            )
            for i in range(2)
        ]
        try:
            for bot_client in bot_clients:
                await bot_client.start(created.room_code, created.room_password)
            bot_ids = [bot_client.player_id for bot_client in bot_clients]
            sent.clear()
            started_at = time.perf_counter()
            await asyncio.sleep(RATE_SECONDS)
            elapsed = time.perf_counter() - started_at
            return [sent[bot_id] / elapsed for bot_id in bot_ids]
        finally:
            for bot_client in bot_clients:
                await bot_client.stop()


@pytest.mark.integration
class TestNeuralNetBotSendRate:
    """A live bot decides at the training cadence, not on every message."""

    @requires_server
    async def test_bounds_input_messages(
        self, server_url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC1.4: two bots holding a direction each stay under the bound."""
        sent = _count_input_messages(monkeypatch)
        rates = await _measure_send_rates(server_url, sent)
        print(f"input messages per second: {[round(rate, 1) for rate in rates]}")
        assert len(rates) == 2
        assert all(0 < rate <= MAX_MESSAGES_PER_SECOND for rate in rates), rates


@pytest.mark.integration
class TestNeuralNetBotControls:
    """A held-then-released shot flies the way the aim bucket points."""

    @requires_server
    async def test_aim_right_shoots_right(self, server_url: str) -> None:
        """AC3.4: aim bucket 0 gives an arrow with positive x velocity."""
        velocities = await _shoot_and_watch(server_url, aim=0)
        assert any(dx > 0 for dx in velocities), velocities

    @requires_server
    async def test_aim_left_shoots_left(self, server_url: str) -> None:
        """AC3.4: aim bucket 8 gives an arrow with negative x velocity."""
        velocities = await _shoot_and_watch(server_url, aim=8)
        assert any(dx < 0 for dx in velocities), velocities
