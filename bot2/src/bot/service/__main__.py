"""Entry point for running the Bot Service.

Usage:
    uv run python -m bot.service

Environment variables:
    BOT_SERVICE_PORT: Port to listen on (default: 8080)
    BOT_SERVICE_HOST: Host to bind (default: 0.0.0.0)
    GAME_SERVER_HTTP_URL: Game server HTTP URL (default: http://localhost:4000)
    GAME_SERVER_WS_URL: Game server WebSocket URL (default: ws://localhost:4000/ws)
    MODEL_REGISTRY_PATH: Path to model registry (optional). Its difficulties.yaml, if
        it has one, is the difficulty map
    DEFAULT_DEVICE: Device for inference (default: cpu)
"""

import logging
import os
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI

from bot.service.bot_manager import BotManager
from bot.service.bot_service import app, set_bot_manager
from bot.service.difficulties import DIFFICULTY_MAP_FILE
from bot.training.registry import ModelRegistry

logger = logging.getLogger(__name__)


def main() -> None:
    """Initialize and run the Bot Service."""
    _configure_logging()

    # Load configuration from environment
    port_str = os.environ.get("BOT_SERVICE_PORT", "8080")
    try:
        port = int(port_str)
    except ValueError:
        logger.error(
            f"Invalid BOT_SERVICE_PORT value: '{port_str}'. Must be an integer."
        )
        raise
    host = os.environ.get("BOT_SERVICE_HOST", "0.0.0.0")  # noqa: S104  container needs an external bind

    service = create_app()
    logger.info(f"Starting Bot Service on {host}:{port}")

    # With proxy_headers, uvicorn would write the address in X-Forwarded-For, which the
    # backend sends for the bot's join, into its access log
    uvicorn.run(service, host=host, port=port, proxy_headers=False)


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


def create_app() -> FastAPI:
    """Return the service's app with a BotManager set up from the environment.

    Also the factory that `task bot2:service:dev` runs uvicorn with.
    """
    _configure_logging()

    # One process has one CPU, and more threads only compete for it
    torch.set_num_threads(1)

    http_url = os.environ.get("GAME_SERVER_HTTP_URL", "http://localhost:4000")
    ws_url = os.environ.get("GAME_SERVER_WS_URL", "ws://localhost:4000/ws")
    registry_path = os.environ.get("MODEL_REGISTRY_PATH")
    device = os.environ.get("DEFAULT_DEVICE", "cpu")

    # Initialize ModelRegistry if path is provided
    registry: ModelRegistry | None = None
    difficulty_map_path: Path | None = None
    if registry_path:
        logger.info(f"Loading model registry from {registry_path}")
        registry = ModelRegistry(registry_path)
        difficulty_map_path = Path(registry_path) / DIFFICULTY_MAP_FILE
    else:
        logger.warning("MODEL_REGISTRY_PATH not set - neural network bots unavailable")

    # Initialize BotManager, which loads the models and then the difficulty map
    manager = BotManager(
        registry=registry,
        http_url=http_url,
        ws_url=ws_url,
        default_device=device,
        difficulty_map_path=difficulty_map_path,
    )
    set_bot_manager(manager)

    logger.info(f"Game server: HTTP={http_url}, WS={ws_url}")
    return app


if __name__ == "__main__":
    main()
