"""Unit tests for the neural network bot, which plays SB3 models on controls."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces
from stable_baselines3 import PPO

from bot.bots import BaseBot, NeuralNetBot, NeuralNetBotConfig, NeuralNetBotRunner
from bot.client import GameClient
from bot.controls import CONTROL_DIMS, Controls, Move, Shoot, map_controls
from bot.models import DEFAULT_TICKS_PER_STEP, TICK_MS, GameState, PlayerState
from bot.observation.egocentric import OWN_FEATURES, EgocentricObservationBuilder
from bot.training.orchestrator_config import OrchestratorConfig

STEP_MS = TICK_MS * DEFAULT_TICKS_PER_STEP
"""Length of one training step, the runner's default decision interval."""


class StubModel:
    """Returns fixed controls and records what it was asked."""

    def __init__(self, controls: Controls) -> None:
        self.controls = controls
        self.observations: list[np.ndarray] = []
        self.deterministic: list[bool] = []

    def predict(
        self, observation: np.ndarray, *, deterministic: bool = False
    ) -> tuple[np.ndarray, Any]:
        self.observations.append(observation)
        self.deterministic.append(deterministic)
        return np.array(self.controls.to_action()), None


class FakeClock:
    """A clock in milliseconds that moves only when told to."""

    def __init__(self) -> None:
        self.now_ms = 0.0

    def __call__(self) -> float:
        return self.now_ms

    def advance(self, ms: float) -> None:
        self.now_ms += ms


def make_player(
    player_id: str = "player-1",
    x: float = 400.0,
    y: float = 400.0,
    *,
    dead: bool = False,
    shooting: bool = False,
    shooting_start_time: float | None = None,
) -> PlayerState:
    return PlayerState(
        id=player_id,
        objectType="player",
        name=player_id,
        x=x,
        y=y,
        dx=0.0,
        dy=0.0,
        dir=0.0,
        rad=20.0,
        h=100,
        dead=dead,
        sht=shooting,
        shooting_start_time=shooting_start_time,
        jc=0,
        ac=4,
    )


def make_state(*players: PlayerState, sim_time_ms: int | None = 0) -> GameState:
    return GameState(players={p.id: p for p in players}, sim_time_ms=sim_time_ms)


class TestNeuralNetBot:
    """NeuralNetBot plays through the observation builder and control mapping."""

    async def test_uses_control_mapping(self) -> None:
        """AC3.1: the bot returns what the control mapping returns."""
        wanted = Controls(move=Move.RIGHT, jump=True, shoot=Shoot.HOLD, aim=6)
        player = make_player(x=300, y=500)
        state = make_state(player, make_player("enemy", 600, 500))
        bot = NeuralNetBot("player-1", StubModel(wanted))
        bot.update_state(state)

        events = await bot.decide_actions()

        assert events == map_controls(Controls(), wanted, player, 800, 800, 0.0)
        assert events  # the stub's controls produce events
        # On the next step the previous controls are the ones just chosen.
        assert await bot.decide_actions() == map_controls(
            wanted, wanted, player, 800, 800, 0.0
        )

    async def test_observation_uses_sim_time_and_previous_controls(
        self,
    ) -> None:
        wanted = Controls(move=Move.LEFT, aim=4)
        model = StubModel(wanted)
        state = make_state(
            make_player(shooting=True, shooting_start_time=1000.0), sim_time_ms=2000
        )
        bot = NeuralNetBot("player-1", model)
        bot.update_state(state)

        await bot.decide_actions()
        await bot.decide_actions()

        builder = EgocentricObservationBuilder()
        np.testing.assert_array_equal(
            model.observations[0], builder.build(state, "player-1", 2000.0, Controls())
        )
        np.testing.assert_array_equal(
            model.observations[1], builder.build(state, "player-1", 2000.0, wanted)
        )

    async def test_chosen_cancel_is_observed(self) -> None:
        """The model sees that it cancelled, until the bot is reset."""
        model = StubModel(Controls(shoot=Shoot.CANCEL))
        state = make_state(make_player(shooting=True, shooting_start_time=0.0))
        bot = NeuralNetBot("player-1", model)
        bot.update_state(state)
        await bot.decide_actions()
        await bot.decide_actions()
        bot.reset()
        await bot.decide_actions()

        prev_shoot = OWN_FEATURES.index("prev_shoot")
        assert [obs[prev_shoot] for obs in model.observations] == [0.0, -1.0, 0.0]

    async def test_state_without_sim_time_raises(self) -> None:
        """The bot does not fall back to a clock of its own."""
        bot = NeuralNetBot("player-1", StubModel(Controls()))
        bot.update_state(make_state(make_player(), sim_time_ms=None))
        with pytest.raises(ValueError, match="no sim time"):
            await bot.decide_actions()

    async def test_catch_waits_for_cooldown_on_sim_time(self) -> None:
        """The mapping gets the same time as the observation."""
        bot = NeuralNetBot("player-1", StubModel(Controls(shoot=Shoot.CANCEL)))
        player = make_player().model_copy(
            update={"catch_cooldown_until": 750.0, "direction": 0.0}
        )
        bot.update_state(make_state(player, sim_time_ms=749))
        assert await bot.decide_actions() == []
        bot.update_state(make_state(player, sim_time_ms=750))
        assert await bot.decide_actions() == [("mouse_right", True, player.x, player.y)]

    async def test_deterministic_by_default_and_configurable(self) -> None:
        model = StubModel(Controls())
        bot = NeuralNetBot("player-1", model)
        bot.update_state(make_state(make_player()))
        await bot.decide_actions()
        sampling = NeuralNetBot(
            "player-1", model, NeuralNetBotConfig(deterministic=False)
        )
        sampling.update_state(make_state(make_player()))
        await sampling.decide_actions()
        assert model.deterministic == [True, False]

    async def test_dead_player_sends_nothing(self) -> None:
        bot = NeuralNetBot("player-1", StubModel(Controls(move=Move.RIGHT)))
        bot.update_state(make_state(make_player(dead=True)))
        assert await bot.decide_actions() == []

    async def test_jump_held_through_death_pressed_on_respawn(self) -> None:
        bot = NeuralNetBot("player-1", StubModel(Controls(jump=True)))
        bot.update_state(make_state(make_player()))
        assert await bot.decide_actions() == [("w", True)]
        bot.update_state(make_state(make_player(dead=True)))
        assert await bot.decide_actions() == []
        bot.update_state(make_state(make_player()))
        assert await bot.decide_actions() == [("w", True)]

    async def test_no_state_or_missing_player_sends_nothing(self) -> None:
        model = StubModel(Controls(move=Move.RIGHT))
        bot = NeuralNetBot("player-1", model)
        assert await bot.decide_actions() == []
        bot.update_state(make_state(make_player("someone-else")))
        assert await bot.decide_actions() == []
        assert model.observations == []

    async def test_reset_forgets_previous_controls(self) -> None:
        wanted = Controls(jump=True)
        bot = NeuralNetBot("player-1", StubModel(wanted))
        bot.update_state(make_state(make_player()))
        assert await bot.decide_actions() == [("w", True)]
        assert await bot.decide_actions() == []
        bot.reset()
        assert await bot.decide_actions() == [("w", True)]

    async def test_plays_an_sb3_model(self) -> None:
        """A fresh SB3 PPO with the controls' spaces drives the bot."""
        builder = EgocentricObservationBuilder()

        class _SpacesEnv(gym.Env[np.ndarray, np.ndarray]):
            def __init__(self) -> None:
                super().__init__()
                self.observation_space = builder.observation_space()
                self.action_space = spaces.MultiDiscrete(list(CONTROL_DIMS))

            def reset(
                self, *, seed: int | None = None, options: dict | None = None
            ) -> tuple[np.ndarray, dict]:
                super().reset(seed=seed)
                return np.zeros(builder.size, dtype=np.float32), {}

            def step(
                self, action: np.ndarray
            ) -> tuple[np.ndarray, float, bool, bool, dict]:
                return np.zeros(builder.size, dtype=np.float32), 0.0, True, False, {}

        model = PPO("MlpPolicy", _SpacesEnv(), seed=0, device="cpu")
        bot = NeuralNetBot("player-1", model)
        bot.update_state(make_state(make_player()))
        events = await bot.decide_actions()
        assert isinstance(events, list)

    def test_extends_base_bot(self) -> None:
        assert issubclass(NeuralNetBot, BaseBot)


class TestNeuralNetBotRunner:
    """The runner decides once per interval and sends every event of it."""

    @pytest.fixture
    def mock_client(self) -> MagicMock:
        client = MagicMock(spec=GameClient)
        client.player_id = "player-1"
        client.send_keyboard_input = AsyncMock()
        client.send_mouse_input = AsyncMock()
        client.send_direction = AsyncMock()
        return client

    async def test_sends_each_event(self, mock_client: MagicMock) -> None:
        wanted = Controls(move=Move.RIGHT, shoot=Shoot.HOLD, aim=4)
        runner = NeuralNetBotRunner(model=StubModel(wanted), client=mock_client)

        await runner.on_game_state(make_state(make_player()))

        mock_client.send_keyboard_input.assert_awaited_once_with("d", True)
        mock_client.send_direction.assert_awaited_once()
        assert mock_client.send_direction.await_args.args[0] == pytest.approx(np.pi / 2)
        mock_client.send_mouse_input.assert_awaited_once()
        button, pressed, x, y = mock_client.send_mouse_input.await_args.args
        assert (button, pressed) == ("left", True)
        assert (x, y) == pytest.approx((400.0, 500.0))

    async def test_sends_cancel_as_right_click(self, mock_client: MagicMock) -> None:
        runner = NeuralNetBotRunner(
            model=StubModel(Controls(shoot=Shoot.CANCEL)), client=mock_client
        )
        player = make_player(shooting=True)
        await runner.on_game_state(make_state(player))
        mock_client.send_mouse_input.assert_awaited_once_with(
            "right", True, player.x, player.y
        )

    async def test_resends_held_move_every_step(self, mock_client: MagicMock) -> None:
        clock = FakeClock()
        runner = NeuralNetBotRunner(
            model=StubModel(Controls(move=Move.RIGHT)),
            client=mock_client,
            clock_ms=clock,
        )
        for _ in range(3):
            await runner.on_game_state(make_state(make_player()))
            clock.advance(STEP_MS)
        assert mock_client.send_keyboard_input.await_count == 3

    async def test_decides_at_interval(self, mock_client: MagicMock) -> None:
        """AC1.1: states every tick for 1.6 s give one decision per 80 ms."""
        clock = FakeClock()
        model = StubModel(Controls(move=Move.RIGHT))
        runner = NeuralNetBotRunner(model=model, client=mock_client, clock_ms=clock)
        for _ in range(80):
            await runner.on_game_state(make_state(make_player()))
            clock.advance(20)
        assert len(model.observations) == pytest.approx(20, abs=1)

    async def test_decides_on_first_state_after_interval(
        self, mock_client: MagicMock
    ) -> None:
        """The decision uses the state that ends the interval, not a skipped one."""
        clock = FakeClock()
        model = StubModel(Controls())
        runner = NeuralNetBotRunner(model=model, client=mock_client, clock_ms=clock)
        await runner.on_game_state(make_state(make_player(x=100)))
        clock.advance(STEP_MS - 1)
        await runner.on_game_state(make_state(make_player(x=200)))
        assert len(model.observations) == 1
        clock.advance(1)
        latest = make_state(make_player(x=300))
        await runner.on_game_state(latest)
        assert len(model.observations) == 2
        assert runner.bot is not None
        assert runner.bot.current_state is latest

    async def test_interval_is_configurable(self, mock_client: MagicMock) -> None:
        clock = FakeClock()
        model = StubModel(Controls())
        runner = NeuralNetBotRunner(
            model=model,
            client=mock_client,
            config=NeuralNetBotConfig(decision_interval_ms=40),
            clock_ms=clock,
        )
        for _ in range(4):
            await runner.on_game_state(make_state(make_player()))
            clock.advance(20)
        assert len(model.observations) == 2

    def test_default_interval_is_one_training_step(self) -> None:
        step_ms = TICK_MS * OrchestratorConfig().ticks_per_step
        assert NeuralNetBotConfig().decision_interval_ms == step_ms == 80

    async def test_skipped_state_keeps_previous_controls(
        self, mock_client: MagicMock
    ) -> None:
        """AC1.2: a skipped state sends nothing and leaves the controls alone."""
        clock = FakeClock()
        model = StubModel(Controls(jump=True))
        runner = NeuralNetBotRunner(model=model, client=mock_client, clock_ms=clock)
        await runner.on_game_state(make_state(make_player()))
        mock_client.send_keyboard_input.assert_awaited_once_with("w", True)
        mock_client.reset_mock()

        # Deciding on this state would send a key, a click and a direction.
        clock.advance(20)
        model.controls = Controls(move=Move.RIGHT, jump=True, shoot=Shoot.HOLD, aim=4)
        await runner.on_game_state(make_state(make_player()))
        # Deciding on this one would count the jump as released.
        clock.advance(20)
        await runner.on_game_state(make_state(make_player(dead=True)))
        mock_client.send_keyboard_input.assert_not_awaited()
        mock_client.send_mouse_input.assert_not_awaited()
        mock_client.send_direction.assert_not_awaited()

        clock.advance(STEP_MS - 40)
        model.controls = Controls()
        await runner.on_game_state(make_state(make_player()))
        mock_client.send_keyboard_input.assert_awaited_once_with("w", False)

    async def test_decides_at_once_after_reset(self, mock_client: MagicMock) -> None:
        """AC1.3: reset ends the interval."""
        model = StubModel(Controls())
        runner = NeuralNetBotRunner(
            model=model, client=mock_client, clock_ms=FakeClock()
        )
        await runner.on_game_state(make_state(make_player()))
        await runner.on_game_state(make_state(make_player()))
        assert len(model.observations) == 1
        runner.reset()
        await runner.on_game_state(make_state(make_player()))
        assert len(model.observations) == 2

    async def test_requires_client(self) -> None:
        runner = NeuralNetBotRunner(model=StubModel(Controls()))
        with pytest.raises(ValueError, match="Client must be set"):
            await runner.on_game_state(make_state(make_player()))

    async def test_requires_player_id(self, mock_client: MagicMock) -> None:
        mock_client.player_id = None
        runner = NeuralNetBotRunner(model=StubModel(Controls()), client=mock_client)
        with pytest.raises(ValueError, match="player_id must be set"):
            await runner.on_game_state(make_state(make_player()))

    async def test_reset_resets_bot(self, mock_client: MagicMock) -> None:
        clock = FakeClock()
        runner = NeuralNetBotRunner(
            model=StubModel(Controls(jump=True)), client=mock_client, clock_ms=clock
        )
        await runner.on_game_state(make_state(make_player()))
        clock.advance(STEP_MS)
        await runner.on_game_state(make_state(make_player()))
        assert mock_client.send_keyboard_input.await_count == 1
        runner.reset()
        await runner.on_game_state(make_state(make_player()))
        assert mock_client.send_keyboard_input.await_count == 2
