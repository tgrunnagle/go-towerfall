"""The Bot Service in an environment like its image's, which has no training group."""

import asyncio
import json
import os
import re
import subprocess
import sys
import tomllib
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from importlib.metadata import packages_distributions
from pathlib import Path

import httpx
import pytest

from bot.config import NetworkConfig
from bot.training.registry import ModelRegistry
from tests.unit.fake_training_server import player_state
from tests.unit.registry_models import add_sb3_model
from tests.unit.service.fake_game_server import FakeGameServer

BOT2_DIR = Path(__file__).parents[3]
START_TIMEOUT_SEC = 60

# Makes each import of a module named in the first argument fail, as if it was not
# installed, and runs the Bot Service
RUN_WITHOUT_MODULES = """
import json, runpy, sys
for module in json.loads(sys.argv.pop()):
    sys.modules[module] = None
runpy.run_module("bot.service", run_name="__main__", alter_sys=True)
"""


def _modules_of_default_groups() -> list[str]:
    """The modules of the packages that the image leaves out.

    torch is in the training group too, as its CUDA build, and the image has another.
    """
    with open(BOT2_DIR / "pyproject.toml", "rb") as f:
        pyproject = tomllib.load(f)
    packages = {
        re.split(r"[^\w-]", requirement)[0]
        for group in pyproject["tool"]["uv"]["default-groups"]
        for requirement in pyproject["dependency-groups"][group]
    }
    # httpx needs httpcore too
    packages -= {"torch", "httpcore"}
    return [
        module
        for module, distributions in packages_distributions().items()
        if packages & {name.lower() for name in distributions}
    ]


def _address_of(service: subprocess.Popen[str]) -> str:
    """The URL that the starting service logs."""
    assert service.stderr is not None
    log = []
    for line in service.stderr:
        log.append(line)
        if match := re.search(r"running on (http://[\d.:]+)", log[-1]):
            return match[1]
    pytest.fail("The Bot Service did not start:\n" + "".join(log))


@asynccontextmanager
async def _service_without_training(
    registry: Path, server: FakeGameServer
) -> AsyncGenerator[httpx.AsyncClient, None]:
    """The Bot Service of a registry, without the packages of the default groups."""
    blocked = _modules_of_default_groups()
    assert {"tensorboard", "matplotlib", "typer", "pytest"} <= set(blocked)
    # asyncio has no subprocesses on the event loop that the tests use on Windows
    service = subprocess.Popen(  # noqa: S603  argv is fixed, no shell
        [sys.executable, "-c", RUN_WITHOUT_MODULES, json.dumps(blocked)],
        env=os.environ
        | {
            "BOT_SERVICE_HOST": "127.0.0.1",
            "BOT_SERVICE_PORT": "0",
            "GAME_SERVER_HTTP_URL": server.http_url,
            "GAME_SERVER_WS_URL": server.ws_url,
            "MODEL_REGISTRY_PATH": str(registry),
        },
        stderr=subprocess.PIPE,
        text=True,
    )
    give_up = asyncio.get_running_loop().call_later(START_TIMEOUT_SEC, service.kill)
    try:
        url = await asyncio.to_thread(_address_of, service)
        async with httpx.AsyncClient(base_url=url, timeout=10) as client:
            yield client
    finally:
        give_up.cancel()
        service.kill()
        service.communicate()


async def _spawn(client: httpx.AsyncClient, **config: str) -> None:
    answer = await client.post(
        "/bots/spawn", json={"room_code": "ABCD", "bot_config": config}
    )
    assert answer.status_code == 200, answer.text


class TestServiceWithoutTraining:
    """AC1.1: the service needs none of the packages of the default groups."""

    async def test_spawns_both_kinds_of_bots(self, tmp_path: Path) -> None:
        model_id = add_sb3_model(ModelRegistry(tmp_path))
        async with (
            FakeGameServer() as server,
            _service_without_training(tmp_path, server) as client,
        ):
            await _spawn(client, bot_type="rule_based")
            await _spawn(client, bot_type="neural_network", model_id=model_id)
            bots = (await client.get("/bots")).json()

        assert [bot["model_id"] for bot in bots] == [None, model_id]

    async def test_plays_a_slot_model(self, tmp_path: Path) -> None:
        """AC1.4 of #507: the service loads a slot model, and the bot it spawns acts
        on the states of a match, which takes a decision of the network."""
        network = NetworkConfig(kind="slots", hidden_sizes=[16], activation="relu")
        model_id = add_sb3_model(ModelRegistry(tmp_path), network=network)
        async with (
            FakeGameServer() as server,
            _service_without_training(tmp_path, server) as client,
        ):
            server.objects = {
                "player": player_state("player", x=200.0),
                "enemy": player_state("enemy", x=400.0),
            }
            await _spawn(client, bot_type="neural_network", model_id=model_id)
            [bot] = (await client.get("/bots")).json()
            assert bot["model_id"] == model_id
            async with asyncio.timeout(20):
                while not {"Key", "Click", "Direction"} & set(server.messages):
                    await server.send_game_state()
                    await asyncio.sleep(0.05)
