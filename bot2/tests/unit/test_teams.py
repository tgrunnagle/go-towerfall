"""Unit tests for teams: who is a teammate, and whose arrow is an enemy's (#459)."""

import pytest

from bot.models import ArrowState, PlayerState
from bot.teams import are_teammates, is_enemy_arrow
from tests.unit.fake_training_server import player_state


def player(player_id: str, team: int | None) -> PlayerState:
    return PlayerState.model_validate(player_state(player_id, team=team))


def arrow(owner: str | None) -> ArrowState:
    return ArrowState.model_validate(
        {
            "id": "a",
            "objectType": "arrow",
            "x": 0.0,
            "y": 0.0,
            "dx": 0.0,
            "dy": 0.0,
            "ag": False,
            "own": owner,
        }
    )


class TestAreTeammates:
    """Two players are teammates when both have a team and it is the same."""

    @pytest.mark.parametrize(
        ("a", "b", "expected"),
        [
            (1, 1, True),
            (1, 2, False),
            (1, None, False),
            (None, 1, False),
            (None, None, False),
        ],
    )
    def test_same_team(self, a: int | None, b: int | None, expected: bool) -> None:
        assert are_teammates(player("a", a), player("b", b)) is expected


class TestIsEnemyArrow:
    """An arrow is an enemy's unless the player or a teammate of it shot it."""

    @pytest.mark.parametrize(
        ("own_team", "owner", "owner_team", "expected"),
        [
            pytest.param(1, "me", None, False, id="own"),
            pytest.param(None, "me", None, False, id="own, no teams"),
            pytest.param(1, "other", 1, False, id="teammate"),
            pytest.param(1, "other", 2, True, id="other team"),
            pytest.param(None, "other", None, True, id="no teams"),
            pytest.param(1, "other", None, True, id="owner of no team"),
            pytest.param(None, "other", 1, True, id="player of no team"),
            pytest.param(1, "gone", None, True, id="owner left"),
            pytest.param(1, None, None, True, id="no owner"),
        ],
    )
    def test_enemy(
        self,
        own_team: int | None,
        owner: str | None,
        owner_team: int | None,
        expected: bool,
    ) -> None:
        players = {"me": player("me", own_team), "other": player("other", owner_team)}
        assert is_enemy_arrow(arrow(owner), "me", players) is expected

    def test_player_not_in_state(self) -> None:
        """Without the player's own state, every other player's arrow is an enemy's."""
        players = {"other": player("other", 1)}
        assert is_enemy_arrow(arrow("other"), "me", players)
        assert not is_enemy_arrow(arrow("me"), "me", players)
