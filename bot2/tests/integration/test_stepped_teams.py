"""Integration test for the teams of a stepped room against a real server.

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose`
sets it). A stepped room created with teams puts its creator on team 1 and
each player who joins on the team the join names.
"""

from typing import Any

import httpx
import pytest

from tests.conftest import requires_server, unique_room_name


def _step(http: httpx.Client, room_id: str, token: str, **entry: Any) -> dict[str, Any]:
    """Send one room entry to POST /api/training/step and return its result."""
    body = http.post(
        "/api/training/step",
        json={
            "ticksPerStep": 1,
            "rooms": [{"roomId": room_id, "playerToken": token, **entry}],
        },
    ).json()
    assert body["success"], f"training step failed: {body}"
    result = body["rooms"][0]
    assert not result.get("errorCode"), f"training step failed: {result}"
    return result


@pytest.mark.integration
class TestSteppedTeams:
    """What a training client sees of the teams of a stepped room."""

    @requires_server
    def test_joins_name_their_teams_in_the_reset_result(self, server_url: str) -> None:
        """AC2.3: joins with team 2, 1 and 2 give teams 1, 2, 1, 2 after a reset."""
        with httpx.Client(base_url=server_url, timeout=10.0) as http:
            created = http.post(
                "/api/createGame",
                json={
                    "playerName": "Creator",
                    "roomName": unique_room_name("SteppedTeams"),
                    "mapType": "default",
                    "trainingMode": True,
                    "stepped": True,
                    "teams": True,
                    "disableRespawn": True,
                },
            ).json()
            assert created["success"], f"createGame failed: {created}"
            room_id, token = created["roomId"], created["playerToken"]
            try:
                player_ids = [created["playerId"]]
                for name, team in (("Second", 2), ("Third", 1), ("Fourth", 2)):
                    joined = http.post(
                        "/api/joinGame",
                        json={
                            "playerName": name,
                            "roomCode": created["roomCode"],
                            "roomPassword": created["roomPassword"],
                            "team": team,
                        },
                    ).json()
                    assert joined["success"], f"joinGame failed: {joined}"
                    player_ids.append(joined["playerId"])

                result = _step(http, room_id, token, reset=True)

                states = result["objectStates"]
                assert [states[pid].get("team") for pid in player_ids] == [1, 2, 1, 2]
            finally:
                _step(http, room_id, token, close=True)
