"""Unit tests for controls and the control mapping."""

import math
from typing import Any

import pytest

from bot.controls import (
    CLICK_DISTANCE_PX,
    CONTROL_DIMS,
    NUM_AIM_BUCKETS,
    Controls,
    Move,
    Shoot,
    aim_bucket_to_radians,
    click_target,
    controls_in_effect,
    map_controls,
)
from bot.models import PlayerState

ROOM = 800.0


def make_player(
    x: float = 400.0,
    y: float = 400.0,
    *,
    shooting: bool = False,
    dead: bool = False,
    direction: float = 0.0,
    catching: bool = False,
    catch_cooldown_until: float | None = None,
) -> PlayerState:
    """A player in an 800 x 800 room."""
    return PlayerState(
        id="p1",
        objectType="player",
        name="P1",
        x=x,
        y=y,
        dx=0.0,
        dy=0.0,
        dir=direction,
        rad=20.0,
        h=100,
        dead=dead,
        sht=shooting,
        cth=catching,
        ccd=catch_cooldown_until,
        jc=0,
        ac=4,
    )


NOW_MS = 10_000.0


def mapped(previous: Controls, wanted: Controls, player: PlayerState) -> list:
    return map_controls(previous, wanted, player, ROOM, ROOM, NOW_MS)


def clicks(events: list) -> list:
    return [e for e in events if e[0] == "mouse_left"]


class TestControls:
    """Controls and the policy's action space."""

    def test_control_dims_order(self) -> None:
        """The action space is MultiDiscrete([3, 2, 2, 2, 3, 16]) in field order."""
        assert CONTROL_DIMS == (3, 2, 2, 2, 3, 16)

    def test_round_trip_through_action(self) -> None:
        controls = Controls(
            move=Move.RIGHT, jump=False, dive=False, dash=True, shoot=Shoot.HOLD, aim=9
        )
        assert controls.to_action() == (2, 0, 0, 1, 1, 9)
        assert Controls.from_action([2, 0, 0, 1, 1, 9]) == controls

    def test_three_valued_shoot(self) -> None:
        """AC3.2: shoot is release, hold or cancel; every value round-trips."""
        for value, shoot in enumerate((Shoot.RELEASE, Shoot.HOLD, Shoot.CANCEL)):
            controls = Controls.from_action([0, 0, 0, 0, value, 5])
            assert controls.shoot is shoot
            assert controls.to_action() == (0, 0, 0, 0, value, 5)
        with pytest.raises(ValueError, match="out of range"):
            Controls.from_action([0, 0, 0, 0, 3, 0])

    def test_from_action_rejects_bad_values(self) -> None:
        with pytest.raises(ValueError, match="Expected 6"):
            Controls.from_action([0, 0, 0, 0, 0])
        with pytest.raises(ValueError, match="out of range"):
            Controls.from_action([3, 0, 0, 0, 0, 0])
        with pytest.raises(ValueError, match="out of range"):
            Controls.from_action([0, 0, 0, 2, 0, 0])
        with pytest.raises(ValueError, match="out of range"):
            Controls.from_action([0, 0, 0, 0, 0, 16])

    def test_aim_buckets(self) -> None:
        """Bucket 0 points along +x and bucket 4 along +y, 22.5 degrees each."""
        assert aim_bucket_to_radians(0) == 0.0
        assert aim_bucket_to_radians(4) == pytest.approx(math.pi / 2)
        assert aim_bucket_to_radians(8) == pytest.approx(math.pi)
        assert aim_bucket_to_radians(1) == pytest.approx(math.radians(22.5))
        assert NUM_AIM_BUCKETS == 16

    def test_neutral_defaults(self) -> None:
        assert Controls().to_action() == (0, 0, 0, 0, 0, 0)


class TestControlMapping:
    """The control mapping turns wanted controls into game events."""

    def test_shoot_edges_click_along_aim(self) -> None:
        """AC1.1: shoot edges click 100 px along the aim from the player."""
        held = Controls(shoot=Shoot.HOLD, aim=0)
        events = mapped(Controls(), held, make_player(400, 400))
        assert events == [("mouse_left", True, 500.0, 400.0)]

        released = Controls(shoot=Shoot.RELEASE, aim=4)
        events = mapped(held, released, make_player(400, 400, shooting=True))
        shot = clicks(events)
        assert len(shot) == 1
        _, pressed, x, y = shot[0]
        assert pressed is False
        assert (x, y) == pytest.approx((400.0, 500.0))

    def test_held_controls_resend_move_only(self) -> None:
        """AC1.2: holding move right and shoot while shooting re-sends key-down D."""
        held = Controls(move=Move.RIGHT, shoot=Shoot.HOLD, aim=3)
        player = make_player(shooting=True, direction=aim_bucket_to_radians(3))
        for _ in range(3):
            assert mapped(held, held, player) == [("d", True)]

    def test_direction_flip_releases_then_presses(self) -> None:
        """AC1.3: move left to move right is key-up A then key-down D."""
        events = mapped(
            Controls(move=Move.LEFT), Controls(move=Move.RIGHT), make_player()
        )
        assert events == [("a", False), ("d", True)]

    def test_move_release_sends_key_up(self) -> None:
        events = mapped(Controls(move=Move.RIGHT), Controls(), make_player())
        assert events == [("d", False)]

    def test_shoot_reconciles_with_observed_state(self) -> None:
        """AC1.4: a dropped click-down is sent again on the next step."""
        held = Controls(shoot=Shoot.HOLD)
        first = mapped(Controls(), held, make_player())
        assert len(clicks(first)) == 1
        # The server dropped the click: the player is still not shooting.
        again = mapped(held, held, make_player(shooting=False))
        assert again == first

    def test_shoot_release_reconciles_with_observed_state(self) -> None:
        """A player observed shooting with shoot not wanted gets a click-up."""
        events = mapped(Controls(), Controls(), make_player(shooting=True))
        assert clicks(events) == [("mouse_left", False, 500.0, 400.0)]

    def test_click_target_stays_in_room_and_dead_player_silent(self) -> None:
        """AC1.5: the click is shortened to the room edge; dead players are silent."""
        events = mapped(Controls(), Controls(shoot=Shoot.HOLD), make_player(790, 400))
        shot = clicks(events)
        assert len(shot) == 1
        _, pressed, x, y = shot[0]
        assert pressed is True
        assert x == pytest.approx(800.0)
        assert y == pytest.approx(400.0)

        wanted = Controls(
            move=Move.LEFT, jump=True, dive=True, dash=True, shoot=Shoot.HOLD, aim=5
        )
        dead = make_player(dead=True)
        assert mapped(Controls(), wanted, dead) == []
        assert mapped(wanted, Controls(), dead) == []

    def test_jump_and_dive_send_edges_only(self) -> None:
        player = make_player()
        down = Controls(jump=True, dive=True)
        assert mapped(Controls(), down, player) == [("w", True), ("s", True)]
        assert mapped(down, down, player) == []
        assert mapped(down, Controls(), player) == [("w", False), ("s", False)]

    def test_dash_sends_edges_only(self) -> None:
        """AC1.1 of #225: one key-down for a dash held three steps, one key-up after."""
        held = Controls(dash=True)
        previous = Controls()
        sent = []
        for wanted in (held, held, held, Controls(), Controls()):
            sent.append(mapped(previous, wanted, make_player()))
            previous = controls_in_effect(wanted, make_player())
        assert sent == [[("space", True)], [], [], [("space", False)], []]

    def test_dash_follows_keys_and_aim(self) -> None:
        """AC1.2 of #225: the server dashes by the keys and the aim it has then."""
        wanted = Controls(move=Move.RIGHT, aim=4, dash=True)
        events = mapped(Controls(move=Move.LEFT), wanted, make_player())
        assert events == [
            ("a", False),
            ("d", True),
            ("direction", pytest.approx(math.pi / 2)),
            ("space", True),
        ]
        wanted = Controls(jump=True, dive=True, aim=4, dash=True, shoot=Shoot.HOLD)
        events = mapped(Controls(), wanted, make_player())
        assert [e[0] for e in events] == ["w", "s", "direction", "space", "mouse_left"]

    def test_aim_change_sends_direction(self) -> None:
        player = make_player()
        events = mapped(Controls(aim=0), Controls(aim=4), player)
        assert len(events) == 1
        tag, radians = events[0]
        assert tag == "direction"
        assert radians == pytest.approx(math.pi / 2)
        aimed = make_player(direction=math.pi / 2)
        assert mapped(Controls(aim=4), Controls(aim=4), aimed) == []

    def test_aim_reconciles_with_observed_direction(self) -> None:
        """An unchanged bucket is re-sent while the observed direction differs."""
        spawned = make_player(direction=3 * math.pi / 2)  # the server's spawn aim
        # First step at bucket 0, the neutral previous aim.
        assert mapped(Controls(), Controls(), spawned) == [("direction", 0.0)]
        # After a respawn resets the direction, the same bucket is re-sent.
        events = mapped(Controls(aim=2), Controls(aim=2), spawned)
        assert len(events) == 1
        assert events[0][0] == "direction"
        assert events[0][1] == pytest.approx(math.pi / 4)
        # Angles a full turn apart are the same direction.
        assert mapped(Controls(), Controls(), make_player(direction=2 * math.pi)) == []

    def test_direction_precedes_click(self) -> None:
        events = mapped(
            Controls(aim=0), Controls(shoot=Shoot.HOLD, aim=8), make_player()
        )
        assert [e[0] for e in events] == ["direction", "mouse_left"]
        assert events[1][2:] == pytest.approx((300.0, 400.0))

    def test_click_skipped_when_no_point_in_room(self) -> None:
        """A player on the edge aiming out has no click; it is retried later."""
        edge = make_player(800, 400)
        assert mapped(Controls(), Controls(shoot=Shoot.HOLD, aim=0), edge) == []
        # Next step, having moved inward, the click goes out.
        inside = make_player(780, 400)
        events = mapped(Controls(shoot=Shoot.HOLD), Controls(shoot=Shoot.HOLD), inside)
        assert len(clicks(events)) == 1

    def test_release_without_in_room_target_fires_along_aim(self) -> None:
        """A release on the edge aiming out still goes, to the unshortened point."""
        edge = make_player(800, 400, shooting=True)
        events = mapped(Controls(shoot=Shoot.HOLD), Controls(shoot=Shoot.RELEASE), edge)
        assert clicks(events) == [("mouse_left", False, 900.0, 400.0)]

    def test_jump_held_through_death_is_pressed_on_respawn(self) -> None:
        """Jump, dive and dash count as released while dead: respawn re-presses them."""
        held = Controls(jump=True, dive=True, dash=True, aim=0)
        dead = make_player(dead=True)
        assert mapped(held, held, dead) == []
        previous = controls_in_effect(held, dead)
        assert previous == Controls(aim=0)
        alive = make_player()
        assert mapped(previous, held, alive) == [
            ("w", True),
            ("s", True),
            ("space", True),
        ]
        # While alive, the wanted controls are the ones in effect.
        assert controls_in_effect(held, alive) == held


class TestMapControls:
    """The shoot control's cancel: a right click, for a cancel or a catch."""

    def test_cancel_sends_right_click_while_shooting(self) -> None:
        """One right-click at a shooting player, whatever its catch cooldown."""
        cancel = Controls(shoot=Shoot.CANCEL)
        held = Controls(shoot=Shoot.HOLD)
        # The player stands on the edge aiming out: a cancel needs no aim point.
        events = mapped(held, cancel, make_player(800, 400, shooting=True))
        assert events == [("mouse_right", True, 800.0, 400.0)]

        cooling = make_player(shooting=True, catch_cooldown_until=NOW_MS + 500)
        assert mapped(held, cancel, cooling) == [("mouse_right", True, 400.0, 400.0)]
        assert mapped(held, cancel, make_player(shooting=True, dead=True)) == []

    @pytest.mark.parametrize(
        ("state", "sent"),
        [
            pytest.param({}, True, id="no cooldown reported"),
            pytest.param({"catch_cooldown_until": 0.0}, True, id="no cooldown"),
            pytest.param({"catch_cooldown_until": NOW_MS}, True, id="cooldown over"),
            pytest.param({"catch_cooldown_until": NOW_MS + 1}, False, id="cooldown"),
            pytest.param(
                {"catching": True, "catch_cooldown_until": NOW_MS + 700},
                False,
                id="window open",
            ),
            pytest.param(
                {"catching": True, "catch_cooldown_until": NOW_MS - 50},
                False,
                id="window open after a catch",
            ),
            pytest.param({"dead": True}, False, id="dead"),
        ],
    )
    def test_cancel_starts_catch_when_idle(
        self, state: dict[str, Any], sent: bool
    ) -> None:
        """One right-click while idle, none in a window, a cooldown or death."""
        cancel = Controls(shoot=Shoot.CANCEL)
        expected = [("mouse_right", True, 400.0, 400.0)] if sent else []
        assert mapped(Controls(), cancel, make_player(**state)) == expected
        # Held as the choice, it repeats only once the state allows it again.
        assert mapped(cancel, cancel, make_player(**state)) == expected

    def test_hold_after_cancel_presses_again(self) -> None:
        """A cancel counts as released, so the next hold starts a new charge."""
        cancel = Controls(jump=True, shoot=Shoot.CANCEL, aim=3)
        previous = controls_in_effect(cancel, make_player(shooting=True))
        assert previous == Controls(jump=True, shoot=Shoot.RELEASE, aim=3)
        assert controls_in_effect(cancel, make_player(dead=True)) == Controls(aim=3)

        held = Controls(jump=True, shoot=Shoot.HOLD, aim=3)
        pressed = clicks(mapped(previous, held, make_player()))
        assert [event[1] for event in pressed] == [True]


class TestClickTarget:
    """Click targets lie along the aim and inside the room."""

    @pytest.mark.parametrize("aim", range(NUM_AIM_BUCKETS))
    def test_full_distance_in_open_room(self, aim: int) -> None:
        target = click_target(400, 400, aim, ROOM, ROOM)
        assert target is not None
        tx, ty = target
        assert math.hypot(tx - 400, ty - 400) == pytest.approx(CLICK_DISTANCE_PX)
        angle = math.atan2(ty - 400, tx - 400) % (2 * math.pi)
        assert angle == pytest.approx(aim_bucket_to_radians(aim), abs=1e-9)

    @pytest.mark.parametrize(
        ("x", "y", "aim"),
        [(10, 10, 10), (790, 790, 2), (5, 400, 8), (400, 3, 12), (795, 5, 14)],
    )
    def test_near_edges_stays_on_ray_inside_room(
        self, x: float, y: float, aim: int
    ) -> None:
        target = click_target(x, y, aim, ROOM, ROOM)
        assert target is not None
        tx, ty = target
        assert 0.0 <= tx <= ROOM
        assert 0.0 <= ty <= ROOM
        angle = math.atan2(ty - y, tx - x) % (2 * math.pi)
        assert angle == pytest.approx(aim_bucket_to_radians(aim), abs=1e-9)

    def test_player_outside_room(self) -> None:
        """Outside the room, aiming away has no target; aiming in has one."""
        assert click_target(-5, 400, 8, ROOM, ROOM) is None
        assert click_target(-5, 400, 0, ROOM, ROOM) == pytest.approx((95.0, 400.0))
        assert click_target(-5, 400, 4, ROOM, ROOM) is None

    def test_on_edge_aiming_along_it(self) -> None:
        """A player on the right edge aiming straight down still clicks."""
        target = click_target(800, 400, 4, ROOM, ROOM)
        assert target == pytest.approx((800.0, 500.0))
