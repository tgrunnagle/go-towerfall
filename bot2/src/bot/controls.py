"""Controls and the control mapping, shared by training and live bots.

A policy chooses **controls**: what a player is holding this step. The
**control mapping** turns the previous controls, the wanted controls and the
player's observed state into the key, click and direction events that make
the game match what is wanted.

The server tracks which move keys a player holds: each key-down sets the
horizontal velocity again, and the held key takes over when a dash, a
commitment (both air moves used) or the 0.2 s after a wall jump ends, during
which keys steer nothing. A wall still zeroes the velocity until the next
key-down. A death, a respawn or a lost connection releases every key. Input for
a dead player, a click outside the room, a shot with no arrows, a press during
a shot cooldown or a catch during a catch window or cooldown is dropped.
So the mapping reconciles against the observed player instead of trusting
what it last sent:

- Move: key-down for the held direction every step while held; key-up on
  release or flip.
- Jump and dive: key-down on the step the control goes from up to down,
  key-up on the step it goes back.
- Dash: the same edges of `space`, after the other keys and the direction
  event, so that the server dashes towards the keys, or along the aim, that
  this step chose.
- Shoot: click-down when hold is wanted and the player is not shooting;
  click-up when release is wanted and the player is shooting. A click-down
  with no in-room target is skipped; a click-up, which the server accepts
  anywhere, then goes to the full-length point along the aim.
- Cancel: a right-click at the player. While it is shooting, that ends the
  charge with no arrow and no cost. Otherwise it starts a catch, and is sent
  only when no catch window is open and no catch cooldown runs, so a policy
  that keeps choosing it does not flood the server.
- Aim: a direction event when the bucket changes, or when the observed
  direction differs from the bucket's angle (the server resets it on spawn
  and respawn).
- Nothing is sent for a dead player.

After each step the caller keeps `controls_in_effect(wanted, player)` as the
next step's previous controls, so a jump, dive or dash held through death is
pressed again on respawn. A caller that steps several ticks at once may never see
the player dead, as it can die and respawn within the step; one told of the death
applies `controls_after_death` to the controls it keeps. The observation is built with `wanted` itself, the
controls the policy chose, so it can tell a cancel from a release.

Usage:
    from bot.controls import CONTROL_DIMS, Controls, map_controls

    action_space = gym.spaces.MultiDiscrete(CONTROL_DIMS)
    wanted = Controls.from_action(policy_output)
    events = map_controls(previous, wanted, player, room_width, room_height, now_ms)
    previous = controls_in_effect(wanted, player)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bot.bots.base_bot import BotAction, KeyboardAction, KeyboardKey
    from bot.models import PlayerState


class Move(IntEnum):
    """Horizontal movement control."""

    NONE = 0
    LEFT = 1
    RIGHT = 2


class Shoot(IntEnum):
    """Shoot control."""

    RELEASE = 0
    HOLD = 1
    CANCEL = 2


NUM_AIM_BUCKETS: int = 16
"""Aim buckets; bucket 0 points along +x and bucket 4 along +y."""

RADIANS_PER_AIM_BUCKET: float = 2 * math.pi / NUM_AIM_BUCKETS
"""22.5 degrees per aim bucket."""

CONTROL_DIMS: tuple[int, ...] = (len(Move), 2, 2, 2, len(Shoot), NUM_AIM_BUCKETS)
"""Choices per control, in field order: move, jump, dive, dash, shoot, aim.

The policy's action space is `MultiDiscrete(CONTROL_DIMS)`.
"""

CLICK_DISTANCE_PX: float = 100.0
"""Farthest distance from the player, along the aim, that a click lands."""

_ANGLE_TOLERANCE = 1e-3
"""Observed and wanted aim angles closer than this (radians) count as equal."""

_AXIS_EPSILON = 1e-12
"""Direction components smaller than this are treated as zero (cos(pi/2) != 0)."""

_MOVE_KEYS: dict[Move, KeyboardKey] = {Move.LEFT: "a", Move.RIGHT: "d"}


def aim_bucket_to_radians(bucket: int) -> float:
    """Angle of an aim bucket in radians, in [0, 2π)."""
    return (bucket % NUM_AIM_BUCKETS) * RADIANS_PER_AIM_BUCKET


@dataclass(frozen=True)
class Controls:
    """What a player is holding this step.

    Attributes:
        move: Horizontal movement (none, left, right)
        jump: True while jump is held down
        dive: True while dive is held down
        dash: True while dash is held down; the server dashes once per press
        shoot: Release, hold, or cancel: a right click, which ends the charge
            with no arrow, or starts a catch when there is no charge
        aim: Aim bucket, 0 to 15
    """

    move: Move = Move.NONE
    jump: bool = False
    dive: bool = False
    dash: bool = False
    shoot: Shoot = Shoot.RELEASE
    aim: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.aim < NUM_AIM_BUCKETS:
            raise ValueError(
                f"Aim bucket must be in [0, {NUM_AIM_BUCKETS}), got {self.aim}"
            )

    @classmethod
    def from_action(cls, action: Sequence[int]) -> Controls:
        """Build controls from one `MultiDiscrete(CONTROL_DIMS)` action.

        Raises:
            ValueError: If the action has the wrong length or a value out of range
        """
        values = [int(v) for v in action]
        if len(values) != len(CONTROL_DIMS):
            raise ValueError(
                f"Expected {len(CONTROL_DIMS)} control values, got {len(values)}"
            )
        for value, n in zip(values, CONTROL_DIMS, strict=True):
            if not 0 <= value < n:
                raise ValueError(f"Control value {value} out of range [0, {n})")
        move, jump, dive, dash, shoot, aim = values
        return cls(
            move=Move(move),
            jump=bool(jump),
            dive=bool(dive),
            dash=bool(dash),
            shoot=Shoot(shoot),
            aim=aim,
        )

    def to_action(self) -> tuple[int, ...]:
        """The `MultiDiscrete(CONTROL_DIMS)` action for these controls."""
        return (
            int(self.move),
            int(self.jump),
            int(self.dive),
            int(self.dash),
            int(self.shoot),
            self.aim,
        )

    @property
    def aim_radians(self) -> float:
        """The aim bucket's angle in radians."""
        return aim_bucket_to_radians(self.aim)


def _ray_interval(
    position: float, direction: float, size: float
) -> tuple[float, float] | None:
    """Distances along a ray, on one axis, at which it lies within [0, size]."""
    if abs(direction) < _AXIS_EPSILON:
        if 0.0 <= position <= size:
            return (-math.inf, math.inf)
        return None
    t1 = -position / direction
    t2 = (size - position) / direction
    return (min(t1, t2), max(t1, t2))


def click_target(
    x: float,
    y: float,
    aim: int,
    room_width: float,
    room_height: float,
) -> tuple[float, float] | None:
    """Where to click for a player at (x, y) aiming at an aim bucket.

    The point lies up to `CLICK_DISTANCE_PX` along the aim angle, shortened
    to the farthest point on that ray inside the room. The server drops
    clicks outside [0, width] x [0, height].

    Returns:
        The click point, or None when no point within `CLICK_DISTANCE_PX`
        beyond the player along the aim lies inside the room
    """
    angle = aim_bucket_to_radians(aim)
    ux, uy = math.cos(angle), math.sin(angle)
    x_range = _ray_interval(x, ux, room_width)
    y_range = _ray_interval(y, uy, room_height)
    if x_range is None or y_range is None:
        return None
    nearest = max(0.0, x_range[0], y_range[0])
    distance = min(CLICK_DISTANCE_PX, x_range[1], y_range[1])
    if distance <= 0.0 or distance < nearest:
        return None
    # Clamp away floating-point overshoot past the room edge.
    return (
        min(room_width, max(0.0, x + distance * ux)),
        min(room_height, max(0.0, y + distance * uy)),
    )


def _aim_point(x: float, y: float, aim: int) -> tuple[float, float]:
    """The point `CLICK_DISTANCE_PX` from (x, y) along an aim bucket."""
    angle = aim_bucket_to_radians(aim)
    return (
        x + CLICK_DISTANCE_PX * math.cos(angle),
        y + CLICK_DISTANCE_PX * math.sin(angle),
    )


def controls_in_effect(wanted: Controls, player: PlayerState) -> Controls:
    """The controls the game holds after this step's events.

    Use it as the next step's previous controls. The server drops a dead
    player's input, so jump, dive and dash count as released while dead and are
    pressed again on the first live step that still wants them. A cancel
    is recorded as released, since nothing is held after it. Shoot and aim
    are mapped against the observed player, and move is pressed every step.
    """
    in_effect = controls_after_death(wanted) if player.dead else wanted
    if wanted.shoot == Shoot.CANCEL:
        in_effect = replace(in_effect, shoot=Shoot.RELEASE)
    return in_effect


def controls_after_death(in_effect: Controls) -> Controls:
    """The controls the game holds once a player has died: a death lets go of
    jump, dive and dash, so they are pressed again if still wanted."""
    return replace(in_effect, jump=False, dive=False, dash=False)


def _same_angle(a: float, b: float) -> bool:
    """Whether two angles in radians point the same way, within a tolerance."""
    return abs(math.remainder(a - b, 2 * math.pi)) <= _ANGLE_TOLERANCE


def _key_edge(previous: bool, wanted: bool, key: KeyboardKey) -> list[KeyboardAction]:
    if wanted and not previous:
        return [(key, True)]
    if previous and not wanted:
        return [(key, False)]
    return []


def _can_catch(player: PlayerState, now_ms: float) -> bool:
    """Whether a right click would open a catch window for an idle player."""
    if player.catching:
        return False
    until = player.catch_cooldown_until
    return until is None or now_ms >= until


def map_controls(
    previous: Controls,
    wanted: Controls,
    player: PlayerState,
    room_width: float,
    room_height: float,
    now_ms: float,
) -> list[BotAction]:
    """Turn the change from previous to wanted controls into game events.

    A pure function: it reads only its arguments and performs no I/O.

    Args:
        previous: Controls in effect after the previous step
        wanted: Controls chosen for this step
        player: The player's observed state this step
        room_width: Room width in pixels
        room_height: Room height in pixels
        now_ms: Current time in milliseconds, on the time base of the
            server's reported cooldown ends

    Returns:
        Events in send order: move, jump and dive keys, then a direction event,
        then the dash key, then a click
    """
    if player.dead:
        return []

    events: list[BotAction] = []

    # Move: release the old direction on release or flip, and press the held
    # direction every step, since a wall zeroes velocity until the next press.
    if previous.move != Move.NONE and previous.move != wanted.move:
        events.append((_MOVE_KEYS[previous.move], False))
    if wanted.move != Move.NONE:
        events.append((_MOVE_KEYS[wanted.move], True))

    events.extend(_key_edge(previous.jump, wanted.jump, "w"))
    events.extend(_key_edge(previous.dive, wanted.dive, "s"))

    # Aim reconciles with the observed direction too: the server resets it on
    # spawn and respawn, and a change chosen while dead is never sent.
    if wanted.aim != previous.aim or not _same_angle(
        player.direction, wanted.aim_radians
    ):
        events.append(("direction", wanted.aim_radians))

    # The server sets a dash's direction on the press, from the keys held and the
    # aim it has then.
    events.extend(_key_edge(previous.dash, wanted.dash, "space"))

    # Shoot reconciles with the observed shooting state, so a dropped click
    # is retried on the next step.
    hold = wanted.shoot == Shoot.HOLD
    if wanted.shoot == Shoot.CANCEL:
        if player.shooting or _can_catch(player, now_ms):
            events.append(("mouse_right", True, player.x, player.y))
    elif hold != player.shooting:
        target = click_target(player.x, player.y, wanted.aim, room_width, room_height)
        if target is None and not hold:
            # The server bounds-checks only the press; a release fires toward
            # the click, so the unshortened point keeps the aim's direction.
            target = _aim_point(player.x, player.y, wanted.aim)
        if target is not None:
            events.append(("mouse_left", hold, target[0], target[1]))

    return events
