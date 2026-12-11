"""Unit tests for the fake training server's request validation."""

from typing import Any

import httpx

from tests.unit.fake_training_server import FakeTrainingServer


def _server_with_room() -> tuple[FakeTrainingServer, httpx.Client]:
    server = FakeTrainingServer()
    client = httpx.Client(base_url="http://fake", transport=server.transport)
    created = client.post(
        "/api/createGame",
        json={"playerName": "a", "roomName": "r", "mapType": "default"},
    ).json()
    client.post(
        "/api/joinGame",
        json={"playerName": "b", "roomCode": created["roomCode"], "roomPassword": "pw"},
    )
    return server, client


def _step(client: httpx.Client, body: dict[str, Any]) -> httpx.Response:
    return client.post("/api/training/step", json=body)


class TestFakeTrainingServerValidation:
    """The fake answers invalid step requests as the real handler does."""

    def test_missing_ticks_is_a_400(self) -> None:
        _, client = _server_with_room()
        response = _step(client, {"rooms": [{"roomId": "room-0"}]})
        assert response.status_code == 400
        assert "ticksPerStep" in response.json()["error"]

    def test_more_than_256_rooms_is_a_400(self) -> None:
        _, client = _server_with_room()
        rooms = [{"roomId": f"room-{i}", "playerToken": "t"} for i in range(257)]
        response = _step(client, {"ticksPerStep": 4, "rooms": rooms})
        assert response.status_code == 400
        assert "at most 256 rooms" in response.json()["error"]

    def test_more_than_16_actions_for_a_player_is_invalid(self) -> None:
        _, client = _server_with_room()
        actions = [{"type": "key", "key": "A", "isDown": True}] * 17
        response = _step(
            client,
            {
                "ticksPerStep": 4,
                "rooms": [
                    {
                        "roomId": "room-0",
                        "playerToken": "token-0",
                        "actions": {"agent-0": actions},
                    }
                ],
            },
        )
        room = response.json()["rooms"][0]
        assert room["errorCode"] == "invalid"
        assert "at most 16" in room["error"]

    def test_any_players_token_is_accepted(self) -> None:
        server, client = _server_with_room()
        room = server.rooms[0]
        for token in (room.agent_token, room.opponent_token):
            response = _step(
                client,
                {
                    "ticksPerStep": 4,
                    "rooms": [{"roomId": "room-0", "playerToken": token}],
                },
            )
            assert "errorCode" not in response.json()["rooms"][0]

    def test_unknown_token_is_forbidden(self) -> None:
        _, client = _server_with_room()
        response = _step(
            client,
            {"ticksPerStep": 4, "rooms": [{"roomId": "room-0", "playerToken": "nope"}]},
        )
        assert response.json()["rooms"][0]["errorCode"] == "forbidden"
