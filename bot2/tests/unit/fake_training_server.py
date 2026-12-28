"""An in-memory stand-in for the game server's stepped-room API.

`FakeTrainingServer` answers `GET /api/maps`, `POST /api/createGame`,
`POST /api/joinGame` and `POST /api/training/step` through an `httpx.MockTransport`, keeping each
room's sim clock, players and stats the way the server reports them. Tests
script its failures and deaths through its attributes, and read every request
it received from `requests`.

The step endpoint validates requests as the real handler does (ticks range;
a room list that is non-empty, at most 256 rooms and without repeats; a
token of one of the room's players; reset entries without actions; seeds
only on reset; close entries with nothing else; actions only for the room's
players, at most 16 each), so a client sending an invalid request fails in unit
tests too.

The opponent's keys and clicks show in its next reported state (horizontal
velocity, shooting and its start time), since the rule-based bot acts on what
it observes. Its position never changes.

Deaths scripted with `kill_agent` and `kill_opponent` change only the stats:
the training rooms respawn a killed player within the tick, so a step never
reports a dead player there. `kill` is for free-for-all rooms, which do not
respawn: its victim is reported dead until the room's reset (`kill_by_hazard` for
a death nobody is credited with). A room created with `teams` puts its creator on
team 1 and each joining player on the team its join names, and reports each
player's team, as a stepped room with teams does. What the respawn
does to the agent's state (position, velocity, aim) is covered by the
integration tests against the real server.
"""

import json
import math
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np

ROOM_WIDTH = 800
ROOM_HEIGHT = 600
TICK_MS = 20
MIN_TICKS_PER_STEP = 1
MAX_TICKS_PER_STEP = 50
MAX_TRAINING_STEP_ROOMS = 256
MAX_ACTIONS_PER_PLAYER = 16
START_SIM_TIME_MS = 1_700_000_000_000
"""Stepped rooms start their clock at a real-looking epoch time, not zero."""

LAYOUTS: dict[str, list[str]] = {
    "default": ["....", "BBBB"],
    "foundry": ["....", "JSCB"],
}
"""The maps `GET /api/maps` lists by default: one with blocks only, and one with
jump pads, spikes and a crumbling platform."""


AGENT_ACTIONS = ("catches", "arrowsShot", "dashes", "arrowPickups", "itemPickups")
"""The player stats that count what the agent did, as `count_agent_action` names them."""


@dataclass
class _FakeRoom:
    room_id: str
    room_code: str
    agent_id: str
    agent_token: str
    opponent_id: str = ""
    opponent_token: str = ""
    extra_opponent_ids: list[str] = field(default_factory=list)
    # Players in the room that no request from the env joined.
    ghost_ids: list[str] = field(default_factory=list)
    dead: set[str] = field(default_factory=set)
    # Each player's team in a room created with teams; empty in any other room
    teams: dict[str, int] = field(default_factory=dict)
    sim_time_ms: int = START_SIM_TIME_MS
    closed: bool = False
    kills: dict[str, int] = field(default_factory=dict)
    deaths: dict[str, int] = field(default_factory=dict)
    stomp_kills: Counter[str] = field(default_factory=Counter)
    agent_actions: Counter[str] = field(default_factory=Counter)
    opponent_state: dict[str, Any] = field(default_factory=dict)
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
    shot_cooldown_until: float | None = None,
    jump_count: int = 0,
    arrow_count: int = 4,
    dashing: bool = False,
    dash_cooldown_until: float = 0.0,
    catching: bool = False,
    catch_cooldown_until: float = 0.0,
    team: int | None = None,
) -> dict[str, Any]:
    """A player's state as the server serialises it, with a team only if given."""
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
        "dsh": dashing,
        "dcd": dash_cooldown_until,
        "cth": catching,
        "ccd": catch_cooldown_until,
    }
    if shooting_start_time is not None:
        state["shts"] = shooting_start_time
    if shot_cooldown_until is not None:
        state["shcd"] = shot_cooldown_until
    if team is not None:
        state["team"] = team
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


def crumble_state(
    crumble_id: str, x: float, y: float, size: float, *, gone: bool = False
) -> dict[str, Any]:
    """A square crumbling platform's state as the server serialises it."""
    return {
        **block_state(crumble_id, x, y, size),
        "objectType": "crumble",
        "gone": gone,
        "goesMs": 0,
    }


def tile_state(tile_id: str, object_type: str, x: float, y: float) -> dict[str, Any]:
    """A 40 px jump pad ("jump_pad") or spikes ("spikes") cell's state."""
    return {
        "id": tile_id,
        "objectType": object_type,
        "x": x,
        "y": y,
        "w": 40.0,
        "h": 40.0,
    }


def item_state(
    item_id: str, kind: str, x: float, y: float, *, taken: bool = False
) -> dict[str, Any]:
    """An item's state as the server serialises it; a taken one is destroyed."""
    return {
        "id": item_id,
        "objectType": "item",
        "x": x,
        "y": y,
        "rad": 15.0,
        "kind": kind,
        "d": taken,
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
        fail_setup_transport: Raise `setup_transport_error` on this many of the
            next createGame/joinGame requests, before handling them
        setup_transport_error: The transport error fail_setup_transport raises
        fail_setup_endpoint: Limit fail_setup_transport to this endpoint
        lose_setup_answer: Handle the next request to this endpoint
            ("/api/createGame" or "/api/joinGame"), then raise
            `httpx.ReadTimeout` instead of answering, as a lost answer does
        ghost_at_creation: Create the next room with a player in it that the
            env did not join, reported in its states and stats
        setup_error: Answer the next createGame with this HTTP 500 error text
        refuse_setting: Answer every createGame that carries this field with
            HTTP 400, as a server that predates the setting does
        extra_objects: Room index -> object states added to every result of the
            room, by ID (a value of None leaves the object out)
        reset_objects: Room index -> object states added to the room's reset
            results only, as the map's jump pads and spikes are
        result_fields: Room index -> top-level fields added to every result of
            the room, such as "lava", "roomEffects" or "cloaked"
        agent_state: Extra agent state fields reported on every result
        random_player_ids: Name players by random IDs, as the real server does,
            instead of readable ones
        ignores_disable_respawn: Answer createGame as a server from before
            disableRespawn, which does not echo it
        malform_next_step: Break the next step response: "non_json",
            "drop_room", "no_sim_time", "no_opponent", "old_player_stats" (the
            stats of a server from before #280), "extra_player" (a player the
            env did not join, in the first room's states and stats) or
            "extra_player_stats" (such a player in its stats only)
        before_step: Step request number (from 1, resets and closes counted) ->
            a callback run as that request arrives, before it is answered, so a
            test can script a step in the middle of an env step
        layouts: The maps `GET /api/maps` lists, map type -> layout
        fail_maps_transport: Raise `httpx.ConnectError` on this many of the next
            `GET /api/maps` requests
        maps_status: Answer every `GET /api/maps` with this HTTP status and an
            error, if set
        maps_body: Answer every `GET /api/maps` with this JSON body, if set
        refuse_teams: Answer every createGame with teams as a server from before
            stepped teams does: HTTP 400 "teams requires roundsToWin"
        reported_teams: Player ID -> the team every result reports for it, in
            place of the team it joined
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
        self.fail_setup_transport = 0
        self.setup_transport_error: type[httpx.TransportError] = httpx.ConnectError
        self.fail_setup_endpoint: str | None = None
        self.lose_setup_answer: str | None = None
        self.ghost_at_creation = False
        self.setup_error: str | None = None
        self.refuse_setting: str | None = None
        self.extra_objects: defaultdict[int, dict[str, Any]] = defaultdict(dict)
        self.reset_objects: defaultdict[int, dict[str, Any]] = defaultdict(dict)
        self.result_fields: defaultdict[int, dict[str, Any]] = defaultdict(dict)
        self.agent_state: dict[str, Any] = {}
        self.random_player_ids = False
        self.ignores_disable_respawn = False
        self.malform_next_step: str | None = None
        self.before_step: dict[int, Callable[[], None]] = {}
        self.layouts: dict[str, list[str]] = {m: list(r) for m, r in LAYOUTS.items()}
        self.fail_maps_transport = 0
        self.maps_status: int | None = None
        self.maps_body: dict[str, Any] | None = None
        self.refuse_teams = False
        self.reported_teams: dict[str, int] = {}
        self._pending_agent_deaths: Counter[int] = Counter()
        self._pending_opponent_deaths: Counter[int] = Counter()
        self._pending_agent_hazard_deaths: Counter[int] = Counter()
        self._pending_opponent_hazard_deaths: Counter[int] = Counter()
        self._pending_agent_stomp_kills: Counter[int] = Counter()
        self._pending_opponent_stomp_kills: Counter[int] = Counter()
        self._pending_agent_actions: defaultdict[int, Counter[str]] = defaultdict(
            Counter
        )
        self._rng = np.random.default_rng(seed)
        self.transport = httpx.MockTransport(self._handle)

    # ------------------------------------------------------------------
    # Scripting
    # ------------------------------------------------------------------

    def kill_agent(self, room_index: int, *, stomp: bool = False) -> None:
        """Count one more death for the room's agent on its next step.

        Calls add up: a step can count several deaths, as a multi-tick step
        with instant respawn can.
        """
        self._pending_agent_deaths[room_index] += 1
        if stomp:
            self._pending_opponent_stomp_kills[room_index] += 1

    def kill_opponent(self, room_index: int, *, stomp: bool = False) -> None:
        """Count one more agent kill (an opponent death) on the room's next step.

        Calls add up, like kill_agent.
        """
        self._pending_opponent_deaths[room_index] += 1
        if stomp:
            self._pending_agent_stomp_kills[room_index] += 1

    def kill_agent_by_hazard(self, room_index: int) -> None:
        """Count one more death for the room's agent on its next step that no
        player is credited with, as spikes, lava or its own bomb give."""
        self._pending_agent_hazard_deaths[room_index] += 1

    def kill_opponent_by_hazard(self, room_index: int) -> None:
        """Count one more death for the room's opponent on its next step that no
        player is credited with."""
        self._pending_opponent_hazard_deaths[room_index] += 1

    def kill(
        self,
        room_index: int,
        killer_id: str,
        victim_id: str,
        *,
        stomp: bool = False,
        respawn: bool = False,
    ) -> None:
        """Count a kill between two players of a free-for-all room at once. The next
        step reports it, and the victim dead until the room's reset, or with
        respawn alive, as a room without disableRespawn does."""
        room = self.rooms[room_index]
        room.kills[killer_id] += 1
        if stomp:
            room.stomp_kills[killer_id] += 1
        room.deaths[victim_id] += 1
        if not respawn:
            room.dead.add(victim_id)

    def kill_by_hazard(self, room_index: int, victim_id: str) -> None:
        """Count a death nobody is credited with (spikes, lava) in a free-for-all
        room at once, reported as `kill` reports one."""
        room = self.rooms[room_index]
        room.deaths[victim_id] += 1
        room.dead.add(victim_id)

    def count_agent_action(self, room_index: int, name: str) -> None:
        """Count one more of `AGENT_ACTIONS` for the room's agent on its next step."""
        self._pending_agent_actions[room_index][name] += 1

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
        if path == "/api/maps":
            if self.fail_maps_transport:
                self.fail_maps_transport -= 1
                raise httpx.ConnectError("connection refused", request=request)
            return self._maps()
        if path in ("/api/createGame", "/api/joinGame"):
            return self._setup(request, path, body)
        if path == "/api/training/step":
            callback = self.before_step.pop(len(self.step_requests()), None)
            if callback is not None:
                callback()
            return self._step(request, body)
        return httpx.Response(404, text="404 page not found")

    def _maps(self) -> httpx.Response:
        if self.maps_status is not None:
            return httpx.Response(self.maps_status, json={"error": "maps unavailable"})
        if self.maps_body is not None:
            return httpx.Response(200, json=self.maps_body)
        return httpx.Response(
            200,
            json={
                "maps": [
                    {
                        "type": map_type,
                        "name": map_type.title(),
                        "canvas_size_x": ROOM_WIDTH,
                        "canvas_size_y": ROOM_HEIGHT,
                        "theme": "meadow",
                        "layout": layout,
                    }
                    for map_type, layout in self.layouts.items()
                ]
            },
        )

    def _setup(
        self, request: httpx.Request, path: str, body: dict[str, Any]
    ) -> httpx.Response:
        """Answer createGame or joinGame, or fail it as the test scripted."""
        if self.fail_setup_transport and self.fail_setup_endpoint in (None, path):
            self.fail_setup_transport -= 1
            raise self.setup_transport_error("transport failure", request=request)
        if path == "/api/createGame":
            response = self._create_game(body)
        else:
            response = self._join_game(body)
        if self.lose_setup_answer == path:
            self.lose_setup_answer = None
            raise httpx.ReadTimeout("timed out reading the answer", request=request)
        return response

    def _create_game(self, body: dict[str, Any]) -> httpx.Response:
        if self.setup_error is not None:
            error, self.setup_error = self.setup_error, None
            return httpx.Response(500, json={"success": False, "error": error})
        if self.refuse_setting is not None and self.refuse_setting in body:
            return httpx.Response(
                400,
                json={
                    "success": False,
                    "error": f'json: unknown field "{self.refuse_setting}"',
                },
            )
        if body.get("teams") and self.refuse_teams:
            return httpx.Response(
                400, json={"success": False, "error": "teams requires roundsToWin"}
            )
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
            agent_id=self._player_id(f"agent-{index}"),
            agent_token=f"token-{index}",
        )
        room.kills[room.agent_id] = 0
        room.deaths[room.agent_id] = 0
        if body.get("teams"):
            room.teams[room.agent_id] = 1
        if self.ghost_at_creation:
            self.ghost_at_creation = False
            ghost_id = self._player_id(f"ghost-{index}")
            room.ghost_ids.append(ghost_id)
            room.kills[ghost_id] = 0
            room.deaths[ghost_id] = 0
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
                **(
                    {"disableRespawn": True}
                    if body.get("disableRespawn") and not self.ignores_disable_respawn
                    else {}
                ),
            },
        )

    def _player_id(self, readable: str) -> str:
        return uuid.uuid4().hex if self.random_player_ids else readable

    def _join_game(self, body: dict[str, Any]) -> httpx.Response:
        room = next(r for r in self.rooms if r.room_code == body["roomCode"])
        team = body.get("team")
        if team is not None and not room.teams:
            return httpx.Response(
                400,
                json={
                    "success": False,
                    "error": "team requires a stepped room with teams",
                },
            )
        player_id = f"opponent-{self.room_index(room.room_id)}"
        if room.opponent_id:
            player_id = self._player_id(
                f"{player_id}-{len(room.extra_opponent_ids) + 1}"
            )
            room.extra_opponent_ids.append(player_id)
        else:
            player_id = self._player_id(player_id)
            room.opponent_id = player_id
            room.opponent_token = f"opponent-token-{room.room_id}"
        room.kills[player_id] = 0
        room.deaths[player_id] = 0
        if room.teams:
            if team is None:
                sizes = Counter(room.teams.values())
                team = 2 if sizes[2] < sizes[1] else 1
            room.teams[player_id] = team
        return httpx.Response(
            200,
            json={
                "success": True,
                "playerId": player_id,
                "playerToken": room.opponent_token,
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

        invalid = self._invalid_request(body)
        if invalid is not None:
            return httpx.Response(400, json={"success": False, "error": invalid})
        ticks = int(body["ticksPerStep"])
        results: list[dict[str, Any]] = []
        for entry in body["rooms"]:
            index = self.room_index(entry["roomId"])
            room = self.rooms[index]
            entry_error = self._invalid_entry(room, entry)
            if entry_error is not None:
                code, message = entry_error
                results.append(
                    {"roomId": room.room_id, "errorCode": code, "error": message}
                )
                continue
            if index in self.room_errors:
                code, message = self.room_errors.pop(index)
                results.append(
                    {"roomId": room.room_id, "errorCode": code, "error": message}
                )
                continue
            if entry.get("close"):
                room.closed = True
                results.append({"roomId": room.room_id})
                continue
            if entry.get("reset"):
                for player_id in room.kills:
                    room.kills[player_id] = 0
                    room.deaths[player_id] = 0
                room.stomp_kills.clear()
                room.agent_actions.clear()
                room.opponent_state = {}
                room.dead.clear()
                results.append(self._result(room, include_blocks=True, index=index))
                continue
            room.received_actions.append(entry.get("actions", {}))
            for event in entry.get("actions", {}).get(room.opponent_id, []):
                self._apply_opponent_event(room, event)
            room.sim_time_ms += ticks * TICK_MS + self.sim_time_skew_ms.pop(index, 0)
            self._count_pending(index, room)
            results.append(self._result(room, include_blocks=False, index=index))
        return self._respond(results)

    def _count_pending(self, index: int, room: _FakeRoom) -> None:
        """Add what the test scripted for the room's next step to its stats."""
        agent_deaths = self._pending_agent_deaths.pop(index, 0)
        room.deaths[room.agent_id] += agent_deaths
        room.kills[room.opponent_id] += agent_deaths
        opponent_deaths = self._pending_opponent_deaths.pop(index, 0)
        room.deaths[room.opponent_id] += opponent_deaths
        room.kills[room.agent_id] += opponent_deaths
        room.deaths[room.agent_id] += self._pending_agent_hazard_deaths.pop(index, 0)
        room.deaths[room.opponent_id] += self._pending_opponent_hazard_deaths.pop(
            index, 0
        )
        room.stomp_kills[room.agent_id] += self._pending_agent_stomp_kills.pop(index, 0)
        room.stomp_kills[room.opponent_id] += self._pending_opponent_stomp_kills.pop(
            index, 0
        )
        room.agent_actions.update(self._pending_agent_actions.pop(index, {}))

    @staticmethod
    def _apply_opponent_event(room: _FakeRoom, event: dict[str, Any]) -> None:
        """Show an input event in the opponent's state, as the real server does."""
        state = room.opponent_state
        if event["type"] == "click":
            if event["isDown"] and not state.get("sht"):
                state.update(sht=True, shts=float(room.sim_time_ms))
            elif not event["isDown"]:
                state["sht"] = False
        elif event["type"] == "key" and event["key"] in ("A", "D"):
            velocity = -300.0 if event["key"] == "A" else 300.0
            if event["isDown"]:
                state["dx"] = velocity
            elif state.get("dx") == velocity:
                state["dx"] = 0.0

    @staticmethod
    def _invalid_request(body: dict[str, Any]) -> str | None:
        """The request-level errors the real handler answers with HTTP 400."""
        ticks = body.get("ticksPerStep")
        if not isinstance(ticks, int) or not (
            MIN_TICKS_PER_STEP <= ticks <= MAX_TICKS_PER_STEP
        ):
            return f"ticksPerStep must be between {MIN_TICKS_PER_STEP} and {MAX_TICKS_PER_STEP}"
        rooms = body.get("rooms") or []
        if not rooms:
            return "rooms must list at least one room"
        if len(rooms) > MAX_TRAINING_STEP_ROOMS:
            return f"rooms must list at most {MAX_TRAINING_STEP_ROOMS} rooms"
        ids = [entry.get("roomId") for entry in rooms]
        if len(set(ids)) != len(ids):
            return "a room is listed more than once"
        return None

    @staticmethod
    def _invalid_entry(
        room: _FakeRoom, entry: dict[str, Any]
    ) -> tuple[str, str] | None:
        """The per-room errors the real handler reports with an error code."""
        if room.closed:
            return ("not_found", "room not found")
        tokens = {room.agent_token, room.opponent_token}
        if not entry.get("playerToken") or entry.get("playerToken") not in tokens:
            return (
                "forbidden",
                "player token does not belong to a player of this room",
            )
        if entry.get("close") and (entry.keys() & {"reset", "seed", "actions"}):
            return ("invalid", "a close entry must not carry reset, seed or actions")
        if entry.get("reset") and entry.get("actions"):
            return ("invalid", "a reset entry must not carry actions")
        if not entry.get("reset") and "seed" in entry:
            return ("invalid", "seed is allowed only with reset")
        players = {room.agent_id, room.opponent_id, *room.extra_opponent_ids}
        for player_id, actions in entry.get("actions", {}).items():
            if player_id not in players:
                return ("invalid", f"actions name {player_id!r}, which is not a player")
            if len(actions) > MAX_ACTIONS_PER_PLAYER:
                return (
                    "invalid",
                    f"player {player_id!r} has {len(actions)} actions; at most "
                    f"{MAX_ACTIONS_PER_PLAYER} are allowed per step",
                )
        return None

    def _respond(self, results: list[dict[str, Any]]) -> httpx.Response:
        malform, self.malform_next_step = self.malform_next_step, None
        if malform == "non_json":
            return httpx.Response(200, text="<html>proxy error</html>")
        if malform == "drop_room":
            results = results[:-1]
        elif malform == "no_sim_time":
            results[0].pop("simTimeMs", None)
        elif malform == "no_opponent":
            room = self.rooms[self.room_index(results[0]["roomId"])]
            results[0]["objectStates"].pop(room.opponent_id, None)
        elif malform in ("extra_player", "extra_player_stats"):
            ghost_id = "ghost-player"
            if malform == "extra_player":
                results[0]["objectStates"][ghost_id] = player_state(ghost_id)
            results[0]["playerStats"][ghost_id] = {
                "kills": 0,
                "deaths": 1,
                "stompKills": 0,
                **dict.fromkeys(AGENT_ACTIONS, 0),
            }
        elif malform == "old_player_stats":
            for stats in results[0]["playerStats"].values():
                for name in ("stompKills", *AGENT_ACTIONS):
                    del stats[name]
        elif malform == "no_pickup_stats":
            for stats in results[0]["playerStats"].values():
                del stats["arrowPickups"], stats["itemPickups"]
        return httpx.Response(200, json={"success": True, "rooms": results})

    def _result(
        self, room: _FakeRoom, include_blocks: bool, index: int
    ) -> dict[str, Any]:
        states: dict[str, Any] = {}
        if self.random_states:
            states.update(self._random_objects(room))
        else:
            states[room.agent_id] = {
                **player_state(room.agent_id, x=200.0),
                **self.agent_state,
            }
            if room.opponent_id:
                states[room.opponent_id] = {
                    **player_state(room.opponent_id, x=600.0),
                    **room.opponent_state,
                }
            for player_id in (*room.extra_opponent_ids, *room.ghost_ids):
                states[player_id] = player_state(player_id, x=400.0)
            for player_id in room.dead:
                states[player_id]["dead"] = True
            for player_id, team in room.teams.items():
                states[player_id]["team"] = self.reported_teams.get(player_id, team)
        if include_blocks:
            for i in range(20):
                states[f"block-{i}"] = block_state(f"block-{i}", i * 40.0, 560.0, 40.0)
            states.update(self.reset_objects[index])
        states.update(self.extra_objects[index])
        states = {object_id: s for object_id, s in states.items() if s is not None}
        return {
            **self.result_fields[index],
            "roomId": room.room_id,
            "simTimeMs": room.sim_time_ms,
            # The real server's JSON encoder sorts them by ID.
            "objectStates": dict(sorted(states.items())),
            "playerStats": {
                player_id: {
                    "kills": room.kills[player_id],
                    "deaths": room.deaths[player_id],
                    "stompKills": room.stomp_kills[player_id],
                    **{
                        name: room.agent_actions[name]
                        if player_id == room.agent_id
                        else 0
                        for name in AGENT_ACTIONS
                    },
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
