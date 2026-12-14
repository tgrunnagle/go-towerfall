"""Neural network bot implementation for TowerFall.

The bot plays a model trained on controls: each step it builds the
egocentric observation, asks the model for controls, and turns them into
game events through the control mapping, exactly as training does.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from bot.bots.base_bot import (
    BaseBot,
    BotAction,
    DirectionAction,
    KeyboardAction,
    MouseAction,
)
from bot.client import GameClient
from bot.controls import Controls, controls_in_effect, map_controls
from bot.models import DEFAULT_TICKS_PER_STEP, TICK_MS, GameState
from bot.observation.egocentric import (
    EgocentricObservationBuilder,
    EgocentricObservationConfig,
)


class ControlsModel(Protocol):
    """A model that picks controls from an observation.

    A Stable-Baselines3 `PPO` with a `MultiDiscrete(CONTROL_DIMS)` action
    space satisfies it.
    """

    def predict(
        self, observation: np.ndarray, *, deterministic: bool = False
    ) -> tuple[np.ndarray, Any]:
        """Return one action (the controls' values) and the model state."""
        ...


def wall_clock_ms() -> float:
    """The wall clock in milliseconds, the time base of the live server."""
    return time.time() * 1000.0


def monotonic_ms() -> float:
    """A monotonic clock in milliseconds, for measuring intervals.

    `time.perf_counter` rather than `time.monotonic`, which on Windows can
    advance in steps of about 16 ms.
    """
    return time.perf_counter() * 1000.0


@dataclass
class NeuralNetBotConfig:
    """Configuration for neural network bot behavior.

    Attributes:
        observation_config: Observation layout; must match the model's
        deterministic: Take the model's most likely controls rather than
            sampling them
        decision_interval_ms: Least wall time between two decisions of a live
            bot (`NeuralNetBotRunner`). Defaults to the sim time one training
            step advances, the cadence the model was trained at
    """

    observation_config: EgocentricObservationConfig | None = None
    deterministic: bool = True
    decision_interval_ms: float = TICK_MS * DEFAULT_TICKS_PER_STEP


class NeuralNetBot(BaseBot):
    """Bot that plays an SB3 model trained on controls."""

    def __init__(
        self,
        player_id: str,
        model: ControlsModel,
        config: NeuralNetBotConfig | None = None,
        clock_ms: Callable[[], float] = wall_clock_ms,
    ) -> None:
        """Initialize the neural network bot.

        Args:
            player_id: Unique identifier for this bot's player
            model: Model that maps an observation to controls
            config: Optional configuration for tuning bot behavior
            clock_ms: Current time in milliseconds, on the server's time base
        """
        super().__init__(player_id)
        self.model = model
        self.config = config or NeuralNetBotConfig()
        self.observation_builder = EgocentricObservationBuilder(
            config=self.config.observation_config
        )
        self._clock_ms = clock_ms
        # What the control mapping starts from, and what the model chose.
        self._previous_controls = Controls()
        self._chosen_controls = Controls()

    async def decide_actions(self) -> list[BotAction]:
        """Choose controls with the model and map them to game events.

        Returns:
            The control mapping's events for this step (none while the
            player is dead or not yet in the game)
        """
        state = self.current_state
        own_player = self.get_own_player()
        if state is None or own_player is None:
            return []

        now_ms = self._clock_ms()
        observation = self.observation_builder.build(
            state, self.player_id, now_ms, self._chosen_controls
        )
        action, _ = self.model.predict(
            observation, deterministic=self.config.deterministic
        )
        wanted = Controls.from_action(np.asarray(action).reshape(-1).tolist())
        events = map_controls(
            self._previous_controls,
            wanted,
            own_player,
            state.canvas_size_x,
            state.canvas_size_y,
            now_ms,
        )
        self._previous_controls = controls_in_effect(wanted, own_player)
        self._chosen_controls = wanted
        return events

    def reset(self) -> None:
        """Forget the previous controls, for a new game or episode."""
        self._previous_controls = Controls()
        self._chosen_controls = Controls()


async def send_bot_action(client: GameClient, action: BotAction) -> None:
    """Send one bot action through a game client."""
    if action[0] == "direction":
        direction_action: DirectionAction = action  # type: ignore[assignment]
        await client.send_direction(direction_action[1])
    elif len(action) == 4:
        mouse_action: MouseAction = action  # type: ignore[assignment]
        button, pressed, x, y = mouse_action
        await client.send_mouse_input(
            "right" if button == "mouse_right" else "left", pressed, x, y
        )
    else:
        keyboard_action: KeyboardAction = action  # type: ignore[assignment]
        key, pressed = keyboard_action
        await client.send_keyboard_input(key, pressed)


class NeuralNetBotRunner:
    """Runs a neural network bot connected to a game server.

    Decides at most once per decision interval, the length of a step in a
    live room, and skips the states that arrive in between. Without the limit
    the bot's own input would prompt its next decision, since the server
    answers every key event with a new state.

    Sends every event the bot returns. The control mapping already decides
    what to send, and deliberately re-sends a held move key every step.
    """

    def __init__(
        self,
        model: ControlsModel,
        client: GameClient | None = None,
        config: NeuralNetBotConfig | None = None,
        clock_ms: Callable[[], float] = monotonic_ms,
    ) -> None:
        """Initialize the bot runner.

        Args:
            model: Model that maps an observation to controls
            client: GameClient for server communication (can be set later)
            config: Optional configuration for the neural net bot
            clock_ms: Monotonic time in milliseconds, which times the decision
                interval
        """
        self.client = client
        self.model = model
        self.config = config or NeuralNetBotConfig()
        self.bot: NeuralNetBot | None = None
        self._clock_ms = clock_ms
        self._last_decision_ms: float | None = None

    async def on_game_state(self, state: GameState) -> None:
        """Handle a game state update: decide and send this step's events.

        A state that arrives less than the decision interval after the last
        decision is skipped: nothing is sent and the bot does not see it.

        Args:
            state: Current game state from the server

        Raises:
            ValueError: If the client is not set or client's player_id is not set
        """
        if self.client is None:
            raise ValueError("Client must be set before calling on_game_state")
        if self.bot is None:
            if self.client.player_id is None:
                raise ValueError(
                    "Client player_id must be set before calling on_game_state"
                )
            self.bot = NeuralNetBot(self.client.player_id, self.model, self.config)

        now_ms = self._clock_ms()
        if (
            self._last_decision_ms is not None
            and now_ms - self._last_decision_ms < self.config.decision_interval_ms
        ):
            return
        self._last_decision_ms = now_ms

        self.bot.update_state(state)
        for action in await self.bot.decide_actions():
            await send_bot_action(self.client, action)

    def reset(self) -> None:
        """Reset the bot runner state for a new game/episode.

        The next state is decided on at once.
        """
        self._last_decision_ms = None
        if self.bot is not None:
            self.bot.reset()
