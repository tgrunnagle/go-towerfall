"""An in-memory stand-in for the game server's stepped-room API.

`FakeTrainingServer` answers `POST /api/createGame`, `POST /api/joinGame` and
`POST /api/training/step` through an `httpx.MockTransport`, keeping each
room's sim clock, players and stats the way the server reports them. Tests
script its failures and deaths through its attributes, and read every request
it received from `requests`.
"""

import json
import math
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np

ROOM_WIDTH = 800
ROOM_HEIGHT = 600
TICK_MS = 20
START_SIM_TIME_MS = 1_700_000_000_000
"""Stepped rooms start their clock at a real-looking epoch time, not zero."""


@dataclass
class _FakeRoom:
    room_id: str
    room_code: str
    agent_id: str
    agent_token: str
    opponent_id: str = ""
    sim_time_ms: int = START_SIM_TIME_MS
    kills: dict[str, int] = field(default_factory=dict)
    deaths: dict[str, int] = field(default_factory=dict)
    received_actions: list[dict[str, list[dict[str, Any]]]] = field(
        default_factory=list
    )


def player_state(
    player_id: str,
    *,
    x: float = 200.0,
    y: float = 300.0,
    dx: float = 0.0,
    dy: float = 0.0,
    direction: float = math.pi * 1.5,
    dead: bool = False,
    shooting: bool = False,
    shooting_start_time: float | None = None,
    jump_count: int = 0,
    arrow_count: int = 4,
) -> dict[str, Any]:
    """A player's state as the server serialises it."""
    state: dict[str, Any] = {
        "id": player_id,
        "objectType": "player",
        "name": player_id,
        "x": x,
        "y": y,
        "dx": dx,
        "dy": dy,
        "dir": direction,
        "rad": 20.0,
        "h": 100,
        "dead": dead,
        "sht": shooting,
        "jc": jump_count,
        "ac": arrow_count,
    }
    if shooting_start_time is not None:
        state["shts"] = shooting_start_time
    return state


def block_state(block_id: str, x: float, y: float, size: float) -> dict[str, Any]:
    """A square block's state as the server serialises it."""
    return {
        "id": block_id,
        "objectType": "block",
        "pts": [
            {"X": x, "Y": y},
            {"X": x + size, "Y": y},
            {"X": x + size, "Y": y + size},
            {"X": x, "Y": y + size},
        ],
    }


class FakeTrainingServer:
    """In-memory stepped rooms behind an `httpx.MockTransport`.

    Attributes:
        requests: (path, JSON body) of every request received, in order
        room_errors: Room index -> (error code, message) to report on the
            next step that lists the room
        sim_time_skew_ms: Room index -> extra milliseconds to add to the
            room's sim time on the next step
        step_status: HTTP status to answer the next step with, if set
        fail_step_transport: Raise a transport error on the next step
        stepped_disabled: Answer createGame as a server without the step API
        step_endpoint_missing: Answer the step endpoint with a 404
        random_states: Fill players and arrows with random values each step
    """

    def __init__(self, seed: int = 0) -> None:
        self.rooms: list[_FakeRoom] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.room_errors: dict[int, tuple[str, str]] = {}
        self.sim_time_skew_ms: dict[int, int] = {}
        self.step_status: int | None = None
        self.fail_step_transport = False
        self.stepped_disabled = False
        self.step_endpoint_missing = False
        self.random_states = False
        self._pending_agent_deaths: set[int] = set()
        self._pending_opponent_deaths: set[int] = set()
        self._rng = np.random.default_rng(seed)
        self.transport = httpx.MockTransport(self._handle)

    # ------------------------------------------------------------------
    # Scripting
    # ------------------------------------------------------------------

    def kill_agent(self, room_index: int) -> None:
        """Count one more death for the room's agent on its next step."""
        self._pending_agent_deaths.add(room_index)

    def kill_opponent(self, room_index: int) -> None:
        """Count one more agent kill (an opponent death) on the room's next step."""
        self._pending_opponent_deaths.add(room_index)

    def step_requests(self) -> list[dict[str, Any]]:
        """Bodies of the training step requests received, in order."""
        return [body for path, body in self.requests if path == "/api/training/step"]

    def room_index(self, room_id: str) -> int:
        return next(i for i, r in enumerate(self.rooms) if r.room_id == room_id)

    # ------------------------------------------------------------------
    # Request handling
    # ------------------------------------------------------------------

    def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        path = request.url.path
        self.requests.append((path, body))
        if path == "/api/createGame":
            return self._create_game(body)
        if path == "/api/joinGame":
            return self._join_game(body)
        if path == "/api/training/step":
            return self._step(request, body)
        return httpx.Response(404, text="404 page not found")

    def _create_game(self, body: dict[str, Any]) -> httpx.Response:
        if body.get("stepped") and self.stepped_disabled:
            return httpx.Response(
                400,
                json={
                    "success": False,
                    "error": "stepped rooms are disabled on this server; start it "
                    "with TRAINING_STEP_API_ENABLED=true to enable them",
                },
            )
        index = len(self.rooms)
        room = _FakeRoom(
            room_id=f"room-{index}",
            room_code=f"CODE{index}",
            agent_id=f"agent-{index}",
            agent_token=f"token-{index}",
        )
        room.kills[room.agent_id] = 0
        room.deaths[room.agent_id] = 0
        self.rooms.append(room)
        return httpx.Response(
            200,
            json={
                "success": True,
                "playerId": room.agent_id,
                "playerToken": room.agent_token,
                "roomId": room.room_id,
                "roomCode": room.room_code,
                "roomName": body["roomName"],
                "roomPassword": "pw",
                "canvasSizeX": ROOM_WIDTH,
                "canvasSizeY": ROOM_HEIGHT,
                "trainingMode": True,
                "stepped": True,
            },
        )

    def _join_game(self, body: dict[str, Any]) -> httpx.Response:
        room = next(r for r in self.rooms if r.room_code == body["roomCode"])
        room.opponent_id = f"opponent-{self.room_index(room.room_id)}"
        room.kills[room.opponent_id] = 0
        room.deaths[room.opponent_id] = 0
        return httpx.Response(
            200,
            json={
                "success": True,
                "playerId": room.opponent_id,
                "playerToken": f"opponent-token-{room.room_id}",
                "roomId": room.room_id,
                "roomCode": room.room_code,
                "isSpectator": False,
                "canvasSizeX": ROOM_WIDTH,
                "canvasSizeY": ROOM_HEIGHT,
            },
        )

    def _step(self, request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        if self.step_endpoint_missing:
            return httpx.Response(404, text="404 page not found")
        if self.fail_step_transport:
            self.fail_step_transport = False
            raise httpx.ConnectError("connection refused", request=request)
        if self.step_status is not None:
            status, self.step_status = self.step_status, None
            return httpx.Response(status, json={"success": False, "error": "boom"})

        ticks = int(body["ticksPerStep"])
        results: list[dict[str, Any]] = []
        for entry in body["rooms"]:
            index = self.room_index(entry["roomId"])
            room = self.rooms[index]
            if index in self.room_errors:
                code, message = self.room_errors.pop(index)
                results.append(
                    {"roomId": room.room_id, "errorCode": code, "error": message}
                )
                continue
            if entry.get("reset"):
                for player_id in room.kills:
                    room.kills[player_id] = 0
                    room.deaths[player_id] = 0
                results.append(self._result(room, include_blocks=True))
                continue
            room.received_actions.append(entry.get("actions", {}))
            room.sim_time_ms += ticks * TICK_MS + self.sim_time_skew_ms.pop(index, 0)
            if index in self._pending_agent_deaths:
                self._pending_agent_deaths.discard(index)
                room.deaths[room.agent_id] += 1
                room.kills[room.opponent_id] += 1
            if index in self._pending_opponent_deaths:
                self._pending_opponent_deaths.discard(index)
                room.deaths[room.opponent_id] += 1
                room.kills[room.agent_id] += 1
            results.append(self._result(room, include_blocks=False))
        return httpx.Response(200, json={"success": True, "rooms": results})

    def _result(self, room: _FakeRoom, include_blocks: bool) -> dict[str, Any]:
        states: dict[str, Any] = {}
        if self.random_states:
            states.update(self._random_objects(room))
        else:
            states[room.agent_id] = player_state(room.agent_id, x=200.0)
            if room.opponent_id:
                states[room.opponent_id] = player_state(room.opponent_id, x=600.0)
        if include_blocks:
            for i in range(20):
                states[f"block-{i}"] = block_state(f"block-{i}", i * 40.0, 560.0, 40.0)
        return {
            "roomId": room.room_id,
            "simTimeMs": room.sim_time_ms,
            "objectStates": states,
            "playerStats": {
                player_id: {
                    "kills": room.kills[player_id],
                    "deaths": room.deaths[player_id],
                }
                for player_id in room.kills
            },
        }

    def _random_objects(self, room: _FakeRoom) -> dict[str, Any]:
        rng = self._rng
        states: dict[str, Any] = {}
        for player_id in (room.agent_id, room.opponent_id):
            shooting = bool(rng.integers(2))
            states[player_id] = player_state(
                player_id,
                x=float(rng.uniform(-60, ROOM_WIDTH + 60)),
                y=float(rng.uniform(-60, ROOM_HEIGHT + 60)),
                dx=float(rng.uniform(-2000, 2000)),
                dy=float(rng.uniform(-2000, 2000)),
                direction=float(rng.uniform(-10, 10)),
                dead=bool(rng.integers(2)),
                shooting=shooting,
                shooting_start_time=(
                    float(room.sim_time_ms - rng.uniform(0, 5000)) if shooting else None
                ),
                jump_count=int(rng.integers(0, 4)),
                arrow_count=int(rng.integers(0, 6)),
            )
        for i in range(int(rng.integers(0, 12))):
            arrow_id = f"arrow-{i}"
            states[arrow_id] = {
                "id": arrow_id,
                "objectType": "arrow",
                "x": float(rng.uniform(-60, ROOM_WIDTH + 60)),
                "y": float(rng.uniform(-60, ROOM_HEIGHT + 60)),
                "dx": float(rng.uniform(-5000, 5000)),
                "dy": float(rng.uniform(-5000, 5000)),
                "dir": float(rng.uniform(-10, 10)),
                "ag": bool(rng.integers(2)),
                "d": bool(rng.integers(2)),
                "own": room.agent_id if rng.integers(2) else room.opponent_id,
            }
        return states
