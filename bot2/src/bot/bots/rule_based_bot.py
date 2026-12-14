"""Rule-based bot implementation for TowerFall."""

import math
import time
from dataclasses import dataclass

import numpy as np

from bot.bots.base_bot import BaseBot, BotAction, KeyboardKey
from bot.bots.dodging import MOVE_SEC, WALK_SPEED, Dodge, choose_dodge
from bot.bots.neural_net_bot import send_bot_action
from bot.bots.shooting_utils import (
    Target,
    arc_is_clear,
    solve_aim,
    unit_vector,
)
from bot.client import GameClient
from bot.geometry import wrapped_displacement
from bot.models import GAME_CONSTANTS, ArrowState, GameState, PlayerState

FULL_CHARGE_SEC = GAME_CONSTANTS.ARROW_MAX_POWER_TIME_SEC
# Longest flight the bot fires at; a full-charge arrow covers 400 px level in it.
MAX_FLIGHT_SEC = 0.5
# Longest flight at full charge, when the shot has to go anyway.
MAX_FLIGHT_AT_FULL_CHARGE_SEC = 1.5
# Distance of the release point from the bot. Far, so that the few pixels the
# bot moves before the server handles the click barely turn the shot.
RELEASE_DISTANCE_PX = 1000.0
# The bot jumps at an enemy this far above it.
JUMP_HEIGHT_PX = 60.0
# It jumps for an arrow this far above it. Touching one takes 30 px or less, but
# the bot stops walking up to DEAD_ZONE_PX to the side, where an arrow little
# more than 20 px above can be out of reach.
ARROW_JUMP_HEIGHT_PX = GAME_CONSTANTS.PLAYER_RADIUS
# The bot does not walk toward a target this close horizontally.
DEAD_ZONE_PX = 20.0
CENTER_DEAD_ZONE_PX = 50.0
# A player on the ground is seen falling for a tick or two between collisions
# with it, at 14 px/s a tick; anything faster is airborne.
GROUNDED_MAX_SPEED = 35.0
# Float error allowed when comparing epoch times given in seconds.
TIME_TOLERANCE_SEC = 1e-6
# The live runner decides at most once per server tick.
MIN_DECISION_INTERVAL_SEC = GAME_CONSTANTS.BASE_TICK_DURATION_SEC


@dataclass(frozen=True)
class RuleBasedBotConfig:
    """Configuration for rule-based bot behavior.

    The defaults are the reference config: the fixed setting every evaluation
    against the `rule_based` stage uses.

    Attributes:
        min_charge_sec: Shortest time the bot holds a shot
        aim_error_deg: Standard deviation, in degrees, of a normal rotation
            applied to each shot
        standoff_px: Horizontal distance at which the bot stops approaching an
            enemy it has a clear shot at
        dodges: Whether the bot dodges enemy arrows
    """

    min_charge_sec: float = 0.25
    aim_error_deg: float = 0.0
    standoff_px: float = 250.0
    dodges: bool = True


LIVE_RULE_BASED_CONFIG = RuleBasedBotConfig(
    min_charge_sec=0.6, aim_error_deg=6.0, standoff_px=250.0
)
"""The setting the bot service gives live bots: slower and less accurate than
the reference config, so that people can beat it."""


class RuleBasedBot(BaseBot):
    """Rule-based bot that closes in on the nearest enemy, shoots and dodges arrows.

    Every decision starts from the observed state, not from what the bot sent
    before: the server drops some input (a click outside the room, a jump with
    none left) and zeroes velocity at walls, so an event counts only once it
    shows. `decide` returns exactly the events to send.
    """

    def __init__(
        self,
        player_id: str,
        config: RuleBasedBotConfig | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Initialize the rule-based bot.

        Args:
            player_id: The unique identifier for this bot's player.
            config: Optional configuration for tuning bot behavior.
            rng: Random generator for the aim error, its only use (unseeded
                if None).
        """
        super().__init__(player_id)
        self.config = config or RuleBasedBotConfig()
        self._rng = rng if rng is not None else np.random.default_rng()
        self.reset()

    def reset(self) -> None:
        """Forget the keys pressed, for a new game, episode or life."""
        # Direction wanted at the last decision: still standing means a wall.
        self._last_direction: KeyboardKey | None = None
        # Move key the bot holds. The server steers by held keys, so one that is
        # never released would take over again later.
        self._held_move_key: KeyboardKey | None = None
        self._jump_held = False
        self._dash_held = False
        # Arrows dodged already: each is dodged at most once.
        self._dodged: set[str] = set()
        # The arrow of the last dodge, and when that move has done its work.
        self._dodging: str | None = None
        self._dodge_until_sec = 0.0

    async def decide_actions(self) -> list[BotAction]:
        """Decide actions at the current wall-clock time.

        The live server's shooting times are wall-clock seconds; a stepped
        room's are its sim time, so the training opponent calls `decide`
        with the room's sim time instead.

        Returns:
            The actions `decide` returns for `time.time()`
        """
        return self.decide(time.time())

    def decide(self, now_sec: float) -> list[BotAction]:
        """Decide the events to send for the current state.

        The bot never reads a clock: a shot's charge is the supplied time
        minus the shooting start time the server reports.

        Args:
            now_sec: The current time in seconds, on the time base of the
                server's shooting start times (the wall clock live, sim time
                in training)

        Returns:
            The events to send, all of them and in order. A dead bot sends
            none, since the server would drop them.
        """
        state = self.current_state
        own = self.get_own_player()
        if state is None or own is None or own.dead:
            self.reset()
            return []

        enemy = self._find_nearest_enemy(state, own)
        target = None if enemy is None else self._target(state, own, enemy)
        dash_release = self._release_dash()
        movement = self._decide_dodge(state, own, now_sec)
        if not movement:
            if self._is_dodging(state, now_sec):
                movement = self._jump_events(own, wanted=False)
            else:
                movement = self._decide_movement(state, own, target)
        return [
            *dash_release,
            *movement,
            *self._decide_shooting(state, own, target, now_sec),
        ]

    # ------------------------------------------------------------------
    # What the bot sees
    # ------------------------------------------------------------------

    @staticmethod
    def _displacement(
        state: GameState, own: PlayerState, other: PlayerState | ArrowState
    ) -> tuple[float, float]:
        return wrapped_displacement(
            own.x, own.y, other.x, other.y, state.canvas_size_x, state.canvas_size_y
        )

    def _find_nearest_enemy(
        self, state: GameState, own: PlayerState
    ) -> PlayerState | None:
        """The living enemy with the shortest wrapped displacement, if any."""
        return min(
            self.get_enemies(),
            key=lambda enemy: math.hypot(*self._displacement(state, own, enemy)),
            default=None,
        )

    def _target(self, state: GameState, own: PlayerState, enemy: PlayerState) -> Target:
        dx, dy = self._displacement(state, own, enemy)
        return Target(
            dx=dx,
            dy=dy,
            velocity_x=enemy.dx,
            velocity_y=enemy.dy,
            airborne=enemy.jump_count > 0 or abs(enemy.dy) > GROUNDED_MAX_SPEED,
            dashing=enemy.dashing,
        )

    # ------------------------------------------------------------------
    # Movement
    # ------------------------------------------------------------------

    def _decide_movement(
        self, state: GameState, own: PlayerState, target: Target | None
    ) -> list[BotAction]:
        """The key events: walk toward the goal, and jump when it is above."""
        direction, goal_above = self._choose_goal(state, own, target)
        blocked = (
            direction is not None
            and direction == self._last_direction
            and own.dx == 0
            and self._can_steer(own)
        )
        self._last_direction = direction
        return [
            *self._move_events(own, direction),
            *self._jump_events(own, wanted=goal_above or blocked),
        ]

    def _choose_goal(
        self, state: GameState, own: PlayerState, target: Target | None
    ) -> tuple[KeyboardKey | None, bool]:
        """The direction to walk in, and whether the goal is a jump above."""
        arrow = self._nearest_grounded_arrow(state, own)
        if own.arrow_count <= 0 and arrow is not None:
            dx, dy = self._displacement(state, own, arrow)
            return self._direction(dx, DEAD_ZONE_PX), dy < -ARROW_JUMP_HEIGHT_PX
        if target is None:
            return self._direction(
                state.canvas_size_x / 2 - own.x, CENTER_DEAD_ZONE_PX
            ), False

        above = target.dy < -JUMP_HEIGHT_PX
        if abs(target.dx) <= self.config.standoff_px and self._has_clear_shot(
            state, own, target
        ):
            return None, above
        return self._direction(target.dx, DEAD_ZONE_PX), above

    def _nearest_grounded_arrow(
        self, state: GameState, own: PlayerState
    ) -> ArrowState | None:
        return min(
            (a for a in state.arrows.values() if a.grounded and not a.destroyed),
            key=lambda arrow: math.hypot(*self._displacement(state, own, arrow)),
            default=None,
        )

    @staticmethod
    def _direction(dx: float, dead_zone: float) -> KeyboardKey | None:
        if abs(dx) <= dead_zone:
            return None
        return "d" if dx > 0 else "a"

    @staticmethod
    def _can_steer(own: PlayerState) -> bool:
        """Whether a move key sets the velocity now, not only once the bot lands."""
        return not own.committed and not own.dashing

    def _move_events(
        self, own: PlayerState, direction: KeyboardKey | None
    ) -> list[BotAction]:
        """Release the held move key if the direction changed, then press the new one.

        A key is pressed again only while the observed velocity calls for it: a
        live server broadcasts every key event, and each broadcast prompts a
        decision, so a key sent on every decision would feed itself. While the
        bot cannot steer, its velocity says nothing about the keys, so a key is
        sent only when the direction changes. The server walks that way by the
        held key as soon as the bot lands.
        """
        events: list[BotAction] = []
        # Whether this decision lets go of the old key. The observed velocity still
        # comes from that key, so it says nothing about the new one.
        released = False
        if self._held_move_key is not None and self._held_move_key != direction:
            events.append((self._held_move_key, False))
            self._held_move_key = None
            released = True

        if not self._can_steer(own):
            if direction is not None and self._held_move_key is None:
                events.append((direction, True))
                self._held_move_key = direction
            return events

        moving: KeyboardKey | None = None
        if own.dx != 0:
            moving = "a" if own.dx < 0 else "d"
        if direction is None:
            if moving is not None and not released:
                # Still walking: the server holds a key this bot does not know of
                events.append((moving, False))
        elif moving != direction or released:
            events.append((direction, True))
            self._held_move_key = direction
        return events

    def _jump_events(self, own: PlayerState, wanted: bool) -> list[BotAction]:
        """Jump, releasing the key on the decision after each press."""
        if self._jump_held:
            self._jump_held = False
            return [("w", False)]
        rising = own.dy < 0
        if wanted and not rising and own.jump_count < GAME_CONSTANTS.PLAYER_MAX_JUMPS:
            self._jump_held = True
            return [("w", True)]
        return []

    # ------------------------------------------------------------------
    # Dodging
    # ------------------------------------------------------------------

    def _release_dash(self) -> list[BotAction]:
        """Release the dash key on the decision after its press."""
        if not self._dash_held:
            return []
        self._dash_held = False
        return [("space", False)]

    def _is_dodging(self, state: GameState, now_sec: float) -> bool:
        """Whether the last dodge still needs its keys held.

        The move was chosen for where it leads with them held. The usual walk
        could turn the bot back into the arrow.
        """
        arrow = None if self._dodging is None else state.arrows.get(self._dodging)
        return (
            arrow is not None
            and not arrow.grounded
            and not arrow.destroyed
            and now_sec < self._dodge_until_sec
        )

    def _decide_dodge(
        self, state: GameState, own: PlayerState, now_sec: float
    ) -> list[BotAction]:
        """The key events of a dodge, in place of the usual ones, if one is called for."""
        if not self.config.dodges:
            return []
        # An arrow that is gone cannot come back.
        self._dodged.intersection_update(state.arrows)
        walk_dx = {None: 0.0, "a": -WALK_SPEED, "d": WALK_SPEED}[self._held_move_key]
        choice = choose_dodge(state, own, now_sec, walk_dx, self._dodged)
        if choice is None:
            return []
        dodge, arrow_id = choice
        self._dodged.add(arrow_id)
        self._dodging = arrow_id
        self._dodge_until_sec = now_sec + MOVE_SEC
        if dodge is Dodge.JUMP:
            events: list[BotAction] = [("w", False)] if self._jump_held else []
            self._jump_held = True
            return [*events, ("w", True)]

        # The server dashes towards all the keys it holds, so only the chosen one
        # may be down. Releasing a key that is not changes nothing.
        key: KeyboardKey = "a" if dodge is Dodge.DASH_LEFT else "d"
        other: KeyboardKey = "d" if dodge is Dodge.DASH_LEFT else "a"
        self._jump_held = False
        self._held_move_key = self._last_direction = key
        self._dash_held = True
        return [
            ("w", False),
            ("s", False),
            (other, False),
            (key, True),
            ("space", True),
        ]

    # ------------------------------------------------------------------
    # Shooting
    # ------------------------------------------------------------------

    def _decide_shooting(
        self,
        state: GameState,
        own: PlayerState,
        target: Target | None,
        now_sec: float,
    ) -> list[BotAction]:
        """The click to send, if any: press, or release along the aim."""
        if not own.shooting:
            if target is None or own.arrow_count <= 0:
                return []
            # The server drops a press during a shot cooldown.
            if (
                own.shot_cooldown_until is not None
                and now_sec + TIME_TOLERANCE_SEC < own.shot_cooldown_until / 1000.0
            ):
                return []
            # The server drops a press outside the room.
            press_x = max(0.0, min(float(state.canvas_size_x), own.x))
            press_y = max(0.0, min(float(state.canvas_size_y), own.y))
            return [("mouse_left", True, press_x, press_y)]

        if target is None:
            # Straight down, so that the arrow lands where it can be picked up.
            return [self._release(own, (0.0, 1.0))]

        if own.shooting_start_time is None:
            return []
        charge_sec = now_sec - own.shooting_start_time / 1000.0 + TIME_TOLERANCE_SEC
        direction = None
        if charge_sec >= self.config.min_charge_sec:
            direction = self._clear_aim(state, own, target, charge_sec)
        if direction is None and charge_sec >= FULL_CHARGE_SEC:
            direction = solve_aim(
                target, charge_sec, MAX_FLIGHT_AT_FULL_CHARGE_SEC
            ) or unit_vector(target.dx, target.dy)
        if direction is None:
            return []
        return [self._release(own, self._with_aim_error(direction))]

    @staticmethod
    def _clear_aim(
        state: GameState, own: PlayerState, target: Target, charge_sec: float
    ) -> tuple[float, float] | None:
        """The aim of a short flight that no block cuts, if there is one."""
        direction = solve_aim(target, charge_sec, MAX_FLIGHT_SEC)
        if direction is None or not arc_is_clear(
            state, (own.x, own.y), direction, target, charge_sec, MAX_FLIGHT_SEC
        ):
            return None
        return direction

    def _has_clear_shot(
        self, state: GameState, own: PlayerState, target: Target
    ) -> bool:
        """Whether a fully charged shot would reach the target from here."""
        return self._clear_aim(state, own, target, FULL_CHARGE_SEC) is not None

    def _with_aim_error(self, direction: tuple[float, float]) -> tuple[float, float]:
        if self.config.aim_error_deg == 0:
            return direction
        angle = math.atan2(direction[1], direction[0]) + math.radians(
            self._rng.normal(0.0, self.config.aim_error_deg)
        )
        return math.cos(angle), math.sin(angle)

    @staticmethod
    def _release(own: PlayerState, direction: tuple[float, float]) -> BotAction:
        return (
            "mouse_left",
            False,
            own.x + direction[0] * RELEASE_DISTANCE_PX,
            own.y + direction[1] * RELEASE_DISTANCE_PX,
        )


class RuleBasedBotRunner:
    """Runs a rule-based bot connected to a live game server.

    Sends every event the bot returns. A state that arrives within one server
    tick of the last decision is skipped: each event sent is broadcast back as
    a new state.
    """

    def __init__(
        self,
        client: GameClient | None = None,
        config: RuleBasedBotConfig | None = None,
    ) -> None:
        """Initialize the bot runner.

        Args:
            client: The game client for server communication (can be set later).
            config: Optional configuration for the rule-based bot.
        """
        self.client = client
        self.config = config
        self.bot: RuleBasedBot | None = None
        self._last_decision_sec: float | None = None

    async def on_game_state(self, state: GameState) -> None:
        """Handle a game state update: decide and send this decision's events.

        Args:
            state: The current game state from the server.

        Raises:
            ValueError: If the client is not set or client's player_id is not set.
        """
        if self.client is None:
            raise ValueError("Client must be set before calling on_game_state")
        if self.bot is None:
            if self.client.player_id is None:
                raise ValueError(
                    "Client player_id must be set before calling on_game_state"
                )
            self.bot = RuleBasedBot(self.client.player_id, self.config)

        # The live server times shots on the wall clock. It can step backward,
        # which must not stop the bot.
        now_sec = time.time()
        if (
            self._last_decision_sec is not None
            and 0 <= now_sec - self._last_decision_sec < MIN_DECISION_INTERVAL_SEC
        ):
            return
        self._last_decision_sec = now_sec

        self.bot.update_state(state)
        for action in self.bot.decide(now_sec):
            await send_bot_action(self.client, action)

    def reset(self) -> None:
        """Reset the bot runner state for a new game/episode."""
        self._last_decision_sec = None
        if self.bot is not None:
            self.bot.reset()
