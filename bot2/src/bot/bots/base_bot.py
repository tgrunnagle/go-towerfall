"""Abstract base class for bot implementations."""

from abc import ABC, abstractmethod
from typing import Literal, TypeAlias

from bot.models import GameState, PlayerState

# Valid keyboard keys for bot actions
KeyboardKey = Literal["w", "a", "s", "d", "space"]

# Valid mouse buttons for bot actions
MouseButton = Literal["mouse_left", "mouse_right"]

# Discriminator for an aim direction update
DirectionTag = Literal["direction"]

# Type aliases for bot actions with typed discriminators
KeyboardAction: TypeAlias = tuple[KeyboardKey, bool]
MouseAction: TypeAlias = tuple[MouseButton, bool, float, float]
# ("direction", radians): set the player's aim direction without clicking
DirectionAction: TypeAlias = tuple[DirectionTag, float]
BotAction: TypeAlias = KeyboardAction | MouseAction | DirectionAction


class BaseBot(ABC):
    """Abstract base class for bot implementations.

    All bot implementations should extend this class and implement
    the decide_actions method to determine movement actions based
    on the current game state.
    """

    def __init__(self, player_id: str) -> None:
        """Initialize the bot.

        Args:
            player_id: The unique identifier for this bot's player.
        """
        self.player_id = player_id
        self.current_state: GameState | None = None

    def update_state(self, state: GameState) -> None:
        """Update the bot's knowledge of game state.

        Args:
            state: The current game state from the server.
        """
        self.current_state = state

    @abstractmethod
    async def decide_actions(self) -> list[BotAction]:
        """Decide which actions to take based on current state.

        Returns:
            List of actions, each is either:
            - KeyboardAction: (key, is_pressed) for keyboard inputs
            - MouseAction: (button, is_pressed, aim_x, aim_y) for mouse inputs
            - DirectionAction: ("direction", radians) for aim direction updates
            Valid keyboard keys are: "w" (jump), "a" (left), "s" (dive), "d" (right),
            "space" (dash).
            Valid mouse buttons are: "mouse_left" (shoot), "mouse_right" (cancel a shot or
            catch).
        """
        pass

    def get_own_player(self) -> PlayerState | None:
        """Get this bot's player state.

        Returns:
            The PlayerState for this bot, or None if not found.
        """
        if self.current_state is None:
            return None
        return self.current_state.players.get(self.player_id)

    def get_enemies(self) -> list[PlayerState]:
        """Get list of enemy player states (alive only).

        In a match with teams a teammate is no enemy: nobody can harm one.

        Returns:
            List of PlayerState objects for all alive enemy players.
        """
        if self.current_state is None:
            return []
        own = self.get_own_player()
        own_team = own.team if own is not None else None
        return [
            p
            for pid, p in self.current_state.players.items()
            if pid != self.player_id
            and not p.dead
            and (own_team is None or p.team != own_team)
        ]
