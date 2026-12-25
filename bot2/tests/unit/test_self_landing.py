"""Unit tests for the self-landings: the agent's own arrows that land near it (#506)."""

from typing import Any

import pytest

from bot.gym.self_landing import SelfLandingTracker
from bot.models import ArrowState, GameState, PlayerState
from tests.unit.fake_training_server import player_state

ME = "me"
FOE = "foe"
MATE = "mate"


def arrow(x: float, y: float = 300.0, *, owner: str = ME, **state: Any) -> ArrowState:
    """An arrow lying at a place, or as `state` says."""
    fields = {"dx": 0.0, "dy": 0.0, "ag": True, "own": owner, "kind": "", **state}
    return ArrowState.model_validate(
        {"id": "arrow", "objectType": "arrow", "x": x, "y": y, **fields}
    )


def flying(x: float, y: float = 200.0, **state: Any) -> ArrowState:
    return arrow(x, y, ag=False, dy=300.0, **state)


def room(
    arrows: dict[str, ArrowState] | None = None,
    *,
    me: dict[str, Any] | None = None,
    foe: dict[str, Any] | None = None,
    mate: dict[str, Any] | None = None,
) -> GameState:
    """The agent at x 200 and its opponent at x 600, unless they say otherwise."""
    players = {
        ME: {**player_state(ME, x=200.0), **(me or {})},
        FOE: {**player_state(FOE, x=600.0), **(foe or {})},
        MATE: {**player_state(MATE, x=230.0), **(mate or {})},
    }
    return GameState(
        players={i: PlayerState.model_validate(p) for i, p in players.items()},
        arrows=arrows or {},
        canvas_size_x=800,
        canvas_size_y=600,
    )


def stats(**mine: int) -> dict[str, dict[str, int]]:
    """Every player's counts: the agent's as given, the others' 0."""
    return {ME: mine, FOE: {}, MATE: {}}


Step = tuple[GameState, dict[str, dict[str, int]]]


def play(*steps: Step, start: GameState | None = None) -> list[int]:
    """The self-landings of each step of an episode, in a room with a teammate."""
    tracker = SelfLandingTracker(radius_px=60)
    tracker.reset(start or room(), stats())
    return [tracker.update(state, counts, ME, [FOE]) for state, counts in steps]


SPLIT = {"left": "", "middle": "split", "right": ""}
"""The arrows of a split shot, and their kinds in flight."""

SHOT = stats(arrowsShot=1)
PICKED_UP = stats(arrowsShot=1, arrowPickups=1)


class TestSelfLanding:
    """Which arrows count, by what the step results show."""

    def test_counts_a_landing_once(self) -> None:
        """An arrow seen in flight counts on the step it lands, and not while it lies,
        moves (a magnet drops it), or is picked up."""
        assert play(
            (room({"a": flying(230)}), SHOT),
            (room({"a": flying(240)}), SHOT),
            (room({"a": arrow(250)}), SHOT),
            (room({"a": arrow(250)}), SHOT),
            (room({"a": flying(220)}), SHOT),
            (room({"a": arrow(210)}), SHOT),
            (room(), PICKED_UP),
        ) == [0, 0, 1, 0, 0, 0, 0]

    def test_counts_a_shot_that_lands_within_its_step(self) -> None:
        assert play((room({"a": arrow(200)}), SHOT)) == [1]

    def test_counts_a_landing_picked_up_within_its_step(self) -> None:
        """An arrow at the agent's feet lands and is picked up between two results,
        whether it was seen in flight or not."""
        assert play((room(), PICKED_UP)) == [1]
        assert play((room({"a": flying(200)}), SHOT), (room(), PICKED_UP)) == [0, 1]

    def test_a_pickup_of_another_arrow_is_not_a_landing(self) -> None:
        """The agent's shot is gone because it hit someone, and the agent picked up an
        arrow that was lying there."""
        lying = {"old": arrow(200, owner=FOE)}
        assert play((room(), PICKED_UP), start=room(lying)) == [0]
        assert play(
            (room({**lying, "a": flying(200)}), SHOT),
            (room(), PICKED_UP),
            start=room(lying),
        ) == [0, 0]
        # The opponent took the arrow that landed
        foe_took = {**SHOT, FOE: {"arrowPickups": 1}}
        assert play((room(), foe_took)) == [0]

    def test_counts_several_arrows(self) -> None:
        both = stats(arrowsShot=2)
        assert play(
            (room({"a": flying(220)}), SHOT),
            (room({"a": flying(230), "b": flying(210)}), both),
            (room({"a": arrow(240), "b": arrow(210)}), both),
        ) == [0, 0, 2]

    def test_distances_wrap(self) -> None:
        """An arrow just past the left edge is near an agent at the right one: the wrap
        period is the canvas and 40 px on each side."""
        at_edge = {"x": 795.0}
        assert play(
            (room({"a": flying(5)}, me=at_edge, foe={"x": 300.0}), SHOT),
            (room({"a": arrow(-30)}, me=at_edge, foe={"x": 300.0}), SHOT),
        ) == [0, 1]
        # and the opponent around the edge is nearer than the agent across the room
        assert play(
            (room({"a": flying(20)}, me={"x": 50.0}, foe={"x": 835.0}), SHOT),
            (room({"a": arrow(0)}, me={"x": 50.0}, foe={"x": 835.0}), SHOT),
        ) == [0, 0]

    @pytest.mark.parametrize(
        ("steps", "start"),
        [
            pytest.param(
                [
                    (room({"a": flying(230)}, foe={"x": 280.0}), SHOT),
                    (room({"a": arrow(250)}, foe={"x": 280.0}), SHOT),
                ],
                None,
                id="nearer to the opponent",
            ),
            pytest.param(
                [
                    (room({"a": flying(230)}), SHOT),
                    (room({"a": arrow(261)}), SHOT),
                ],
                None,
                id="outside the radius",
            ),
            pytest.param(
                [
                    (room({"a": flying(230, kind="bomb")}), SHOT),
                    (room({"a": arrow(230, kind="bomb")}), SHOT),
                    (room({"a": arrow(230)}), SHOT),
                ],
                room(me={"itm": "bomb"}),
                id="an item's power, which ends as it lands",
            ),
            pytest.param(
                [(room({"a": arrow(210)}), SHOT)],
                room(me={"itm": "bouncy"}),
                id="an item's power, landed within its step",
            ),
            pytest.param(
                [(room(), PICKED_UP)],
                room(me={"itm": "swap"}),
                id="an item's power, picked up within its step",
            ),
            pytest.param(
                [
                    (
                        room({i: flying(220, kind=k) for i, k in SPLIT.items()}),
                        SHOT,
                    ),
                    (room({i: arrow(220) for i in SPLIT}), SHOT),
                ],
                room(me={"itm": "split"}),
                id="the three arrows of a split shot",
            ),
            pytest.param(
                [
                    (room({"a": flying(230, owner=FOE)}), stats()),
                    (room({"a": arrow(230, owner=FOE)}), stats()),
                ],
                None,
                id="the opponent's arrow",
            ),
            pytest.param(
                [
                    (room({"a": flying(230, owner=MATE)}), stats()),
                    (room({"a": arrow(230, owner=MATE)}), stats()),
                ],
                None,
                id="the teammate's arrow",
            ),
            pytest.param(
                [(room({"a": arrow(210)}), stats(deaths=1))],
                None,
                id="dropped by the agent's death",
            ),
            pytest.param(
                [(room({"a": arrow(210)}), stats(deaths=1, arrowsShot=1))],
                None,
                id="dropped by the agent's death, in the step of a shot",
            ),
            pytest.param(
                [(room({"a": arrow(210)}), stats())],
                None,
                id="dropped when a shield popped",
            ),
            pytest.param(
                [
                    (room({"a": flying(230)}), SHOT),
                    (room(), {**PICKED_UP, FOE: {"deaths": 1}}),
                ],
                None,
                id="the arrow of a player it killed, who respawned",
            ),
            pytest.param(
                [(room(), {**PICKED_UP, FOE: {"deaths": 1}})],
                None,
                id="the arrow of a player it killed at point-blank range",
            ),
            pytest.param(
                [
                    (room({"a": flying(230)}, foe={"fx": {"shield": 0}}), SHOT),
                    (room(), PICKED_UP),
                ],
                None,
                id="the arrow of a player whose shield it popped",
            ),
            pytest.param(
                [
                    (room({"a": flying(230)}), SHOT),
                    (room({"a": arrow(230)}, foe={"dead": True}), SHOT),
                ],
                None,
                id="no living opponent",
            ),
            pytest.param(
                [
                    (room({"a": flying(230)}), SHOT),
                    (room({"a": arrow(230)}, me={"dead": True}), SHOT),
                ],
                None,
                id="a dead agent",
            ),
        ],
    )
    def test_exemptions(self, steps: list[Step], start: GameState | None) -> None:
        """AC1.4: nothing counts when the arrow lands nearer to the opponent or outside
        the radius, has an item's power, is another player's, or was dropped."""
        assert play(*steps, start=start) == [0] * len(steps)

    def test_the_nearest_living_opponent_counts(self) -> None:
        """In a free-for-all an arrow nearer to either opponent is free, whichever is
        listed first, and a dead opponent beside it does not make it so."""
        for opponents in ([FOE, MATE], [MATE, FOE]):
            for dead, landings in ((False, 0), (True, 1)):
                other = {"x": 240.0, "dead": dead}
                tracker = SelfLandingTracker(radius_px=60)
                tracker.reset(room(mate=other), stats())
                in_flight = room({"a": flying(230)}, mate=other)
                assert tracker.update(in_flight, SHOT, ME, opponents) == 0
                landed = room({"a": arrow(230)}, mate=other)
                assert tracker.update(landed, SHOT, ME, opponents) == landings

    def test_an_episode_starts_afresh(self) -> None:
        """An arrow in flight at the end of an episode is not one of the next."""
        tracker = SelfLandingTracker(radius_px=60)
        tracker.reset(room(), stats())
        assert tracker.update(room({"a": flying(230)}), SHOT, ME, [FOE]) == 0
        tracker.reset(room(), stats())
        assert tracker.update(room({"a": arrow(230)}), stats(), ME, [FOE]) == 0
