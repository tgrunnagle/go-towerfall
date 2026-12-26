"""A game server as a bot of the Bot Service sees it.

It can hang, refuse or go quiet at each step of a join, which the real one does not
do on demand.
"""

import asyncio
import json
from types import TracebackType
from typing import Literal, Self

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

HOST = "127.0.0.1"

JOINED = {
    "success": True,
    "playerId": "player",
    "playerToken": "token",
    "roomId": "room",
    "roomCode": "ABCD",
    "isSpectator": False,
    "canvasSizeX": 800,
    "canvasSizeY": 800,
}

GAME_STATE = json.dumps(
    {
        "type": "GameState",
        "payload": {
            "fullUpdate": True,
            "simTimeMs": 1,
            "objectStates": {},
            "events": [],
        },
    }
)


class FakeGameServer:
    """Answers joins over HTTP, and serves the WebSocket connections that follow.

    Attributes:
        hang_at: The step at which it does not answer, if any
        join_status: HTTP status of the answer to a join, or None to close the
            connection without an answer
        join_body: Body of that answer
        join_headers: Headers of that answer
        rejoin: Payload of the answer to a RejoinGame message
        joins: Headers, with lower-case names, and body of each join
        connections: The open WebSocket connections
        objects: The object states that `send_game_state` sends
        messages: Type of each other message of a player, such as `Key`
        exits: How many ExitGame messages came
        hung: Set once a request reached the step at hang_at, and was left without
            an answer
    """

    def __init__(
        self, hang_at: Literal["join", "websocket", "rejoin"] | None = None
    ) -> None:
        self.hang_at = hang_at
        self.join_status: int | None = 200
        self.join_body = json.dumps(JOINED)
        self.join_headers: dict[str, str] = {}
        self.rejoin: dict[str, object] = {"success": True}
        self.joins: list[tuple[dict[str, str], dict[str, object]]] = []
        self.connections: set[ServerConnection] = set()
        self.exits = 0
        self.objects: dict[str, object] = {}
        self.messages: list[str] = []
        self.hung = asyncio.Event()
        self._stopping = asyncio.Event()
        self._http: asyncio.Server | None = None
        self._ws: Server | None = None

    async def __aenter__(self) -> Self:
        self._http = await asyncio.start_server(self._answer_join, HOST, 0)
        self._ws = await serve(
            self._play, HOST, 0, process_request=self._before_upgrade
        )
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._stopping.set()
        assert self._http is not None and self._ws is not None
        self._http.close()
        self._ws.close()
        await self._ws.wait_closed()

    @property
    def http_url(self) -> str:
        assert self._http is not None
        return f"http://{HOST}:{self._http.sockets[0].getsockname()[1]}"

    @property
    def ws_url(self) -> str:
        assert self._ws is not None
        return f"ws://{HOST}:{next(iter(self._ws.sockets)).getsockname()[1]}/ws"

    async def send_game_state(self) -> None:
        state = json.loads(GAME_STATE)
        state["payload"]["objectStates"] = self.objects
        for connection in list(self.connections):
            await connection.send(json.dumps(state))

    async def close_connections(self) -> None:
        for connection in list(self.connections):
            await connection.close()

    async def _answer_join(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).decode()
        headers = {
            name.lower(): value.strip()
            for name, _, value in (line.partition(":") for line in head.splitlines())
            if value
        }
        body = await reader.readexactly(int(headers["content-length"]))
        self.joins.append((headers, json.loads(body)))
        if self.hang_at == "join":
            self.hung.set()
            await self._stopping.wait()
        elif self.join_status is not None:
            answer = self.join_body.encode()
            lines = [f"HTTP/1.1 {self.join_status} Status"]
            extra = {"Content-Length": str(len(answer)), **self.join_headers}
            lines += [f"{name}: {value}" for name, value in extra.items()]
            writer.write("\r\n".join([*lines, "", ""]).encode() + answer)
            await writer.drain()
        writer.close()

    async def _before_upgrade(
        self, connection: ServerConnection, request: Request
    ) -> Response | None:
        if self.hang_at == "websocket":
            self.hung.set()
            await self._stopping.wait()
        return None

    async def _play(self, connection: ServerConnection) -> None:
        self.connections.add(connection)
        try:
            async for message in connection:
                match json.loads(message)["type"]:
                    case "RejoinGame" if self.hang_at != "rejoin":
                        answer = {"type": "RejoinGameResponse", "payload": self.rejoin}
                        await connection.send(json.dumps(answer))
                        await connection.send(GAME_STATE)
                    case "RejoinGame":
                        self.hung.set()
                    case "ExitGame":
                        self.exits += 1
                    case other:
                        self.messages.append(other)
        except ConnectionClosed:
            pass
        finally:
            self.connections.discard(connection)
