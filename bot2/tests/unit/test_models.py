"""Unit tests for bot Pydantic models.

Tests cover:
- Model validation with real game state JSON samples
- Serialization produces valid JSON for server
- GameState.from_update() correctly parses GameUpdate into typed objects
- All imports work correctly
"""

import pytest

from bot.models import (
    GAME_CONSTANTS,
    ArrowState,
    BlockState,
    BotActionRequest,
    CreateGameRequest,
    CreateGameResponse,
    GameConstants,
    GameState,
    GameUpdate,
    JoinGameRequest,
    KeyStatusRequest,
    LavaInfo,
    MessageTypes,
    ObjectTypes,
    PlayerClickRequest,
    PlayerState,
    Point,
    RejoinGameRequest,
    RejoinGameResponse,
    StateKeys,
    WebSocketMessage,
)
from tests.unit.fake_training_server import player_state


class TestPointModel:
    """Tests for Point model."""

    def test_point_creation(self) -> None:
        """Test basic point creation."""
        # Use alias names (X, Y) for type checker compatibility
        point = Point(X=100.0, Y=200.0)
        assert point.x == 100.0
        assert point.y == 200.0

    def test_point_from_json(self) -> None:
        """Test point parsing from JSON."""
        data = {"x": 150.5, "y": 250.5}
        point = Point.model_validate(data)
        assert point.x == 150.5
        assert point.y == 250.5

    def test_point_serialization(self) -> None:
        """Test point serialization to dict."""
        # Use alias names (X, Y) for type checker compatibility
        point = Point(X=100.0, Y=200.0)
        data = point.model_dump()
        assert data == {"x": 100.0, "y": 200.0}


class TestPlayerStateModel:
    """Tests for PlayerState model."""

    @pytest.fixture
    def player_json(self) -> dict:
        """Sample player state JSON from server."""
        return {
            "id": "player-123",
            "objectType": "player",
            "name": "TestBot",
            "x": 400.0,
            "y": 300.0,
            "dx": 5.0,
            "dy": -10.0,
            "dir": 0.0,
            "rad": 20.0,
            "h": 100,
            "dead": False,
            "sht": False,
            "jc": 0,
            "ac": 4,
        }

    def test_player_state_parsing(self, player_json: dict) -> None:
        """Test parsing player state from server JSON."""
        player = PlayerState.model_validate(player_json)

        assert player.id == "player-123"
        assert player.object_type == "player"
        assert player.name == "TestBot"
        assert player.x == 400.0
        assert player.y == 300.0
        assert player.dx == 5.0
        assert player.dy == -10.0
        assert player.direction == 0.0
        assert player.radius == 20.0
        assert player.health == 100
        assert player.dead is False
        assert player.shooting is False
        assert player.jump_count == 0
        assert player.arrow_count == 4

    def test_player_state_serialization(self, player_json: dict) -> None:
        """Test player state serialization with aliases."""
        player = PlayerState.model_validate(player_json)
        data = player.model_dump(by_alias=True)

        # Verify aliases are used
        assert data["objectType"] == "player"
        assert data["dir"] == 0.0
        assert data["rad"] == 20.0
        assert data["h"] == 100
        assert data["sht"] is False
        assert data["jc"] == 0
        assert data["ac"] == 4

    def test_player_state_with_shooting(self) -> None:
        """Test player state while shooting."""
        data = {
            "id": "player-456",
            "objectType": "player",
            "name": "Archer",
            "x": 200.0,
            "y": 400.0,
            "dx": 0.0,
            "dy": 0.0,
            "dir": 1.57,
            "rad": 20.0,
            "h": 80,
            "dead": False,
            "sht": True,
            "shts": 1234567.89,
            "jc": 1,
            "ac": 3,
        }
        player = PlayerState.model_validate(data)
        assert player.shooting is True
        assert player.shooting_start_time == 1234567.89


class TestPlayerState:
    """The over-charge rule's state, as the server reports it."""

    def test_parses_catch_state(self) -> None:
        """`cth` and `ccd` parse; absent, there is no window or cooldown."""
        data = player_state("p1", catching=True, catch_cooldown_until=750.0)
        player = PlayerState.model_validate(data)
        assert player.catching
        assert player.catch_cooldown_until == 750.0
        del data[StateKeys.CATCHING], data[StateKeys.CATCH_COOLDOWN_UNTIL]
        player = PlayerState.model_validate(data)
        assert not player.catching
        assert player.catch_cooldown_until is None

    def test_parses_shot_cooldown_until(self) -> None:
        """AC1.1: `shcd` parses into shot_cooldown_until; absent, it is None."""
        data = {
            "id": "player-1",
            "objectType": "player",
            "name": "Archer",
            "x": 200.0,
            "y": 400.0,
            "dx": 0.0,
            "dy": 0.0,
            "dir": 0.0,
            "rad": 20.0,
            "h": 100,
            "dead": False,
            "sht": False,
            "jc": 0,
            "ac": 4,
        }
        assert PlayerState.model_validate(data).shot_cooldown_until is None
        player = PlayerState.model_validate(
            {**data, StateKeys.SHOT_COOLDOWN_UNTIL: 5000.0}
        )
        assert player.shot_cooldown_until == 5000.0

    def test_parses_dash_state(self) -> None:
        """#223: `dsh` and `dcd` parse; absent, the player is not dashing."""
        data = player_state("player-1", dashing=True, dash_cooldown_until=650.0)
        player = PlayerState.model_validate(data)
        assert player.dashing
        assert player.dash_cooldown_until == 650.0
        del data[StateKeys.DASHING], data[StateKeys.DASH_COOLDOWN_UNTIL]
        player = PlayerState.model_validate(data)
        assert not player.dashing
        assert player.dash_cooldown_until is None

    @pytest.mark.parametrize(
        ("jump_count", "committed"), [(0, False), (1, False), (2, True)]
    )
    def test_committed_by_the_last_air_move(
        self, jump_count: int, committed: bool
    ) -> None:
        player = PlayerState.model_validate(
            player_state("player-1", jump_count=jump_count)
        )
        assert player.committed is committed


class TestArrowStateModel:
    """Tests for ArrowState model."""

    def test_arrow_state_parsing(self) -> None:
        """Test parsing arrow state from server JSON."""
        data = {
            "id": "arrow-789",
            "objectType": "arrow",
            "x": 300.0,
            "y": 250.0,
            "dx": 15.0,
            "dy": -5.0,
            "dir": -0.32,
            "ag": False,
        }
        arrow = ArrowState.model_validate(data)

        assert arrow.id == "arrow-789"
        assert arrow.object_type == "arrow"
        assert arrow.x == 300.0
        assert arrow.y == 250.0
        assert arrow.dx == 15.0
        assert arrow.dy == -5.0
        assert arrow.direction == -0.32
        assert arrow.grounded is False
        assert arrow.destroyed is False

    def test_arrow_state_grounded(self) -> None:
        """Test arrow state when grounded."""
        data = {
            "id": "arrow-101",
            "objectType": "arrow",
            "x": 500.0,
            "y": 600.0,
            "dx": 0.0,
            "dy": 0.0,
            "ag": True,
        }
        arrow = ArrowState.model_validate(data)
        assert arrow.grounded is True

    def test_arrow_state_serialization(self) -> None:
        """Test arrow state serialization with aliases."""
        arrow = ArrowState.model_validate(
            {
                "id": "arrow-1",
                "objectType": "arrow",
                "x": 100.0,
                "y": 200.0,
                "dx": 10.0,
                "dy": -5.0,
                "ag": False,
            }
        )
        data = arrow.model_dump(by_alias=True)
        assert data["objectType"] == "arrow"
        assert data["ag"] is False


class TestBlockStateModel:
    """Tests for BlockState model."""

    def test_block_state_parsing(self) -> None:
        """Test parsing block state with polygon points."""
        data = {
            "id": "block-001",
            "objectType": "block",
            "pts": [
                {"x": 0.0, "y": 0.0},
                {"x": 100.0, "y": 0.0},
                {"x": 100.0, "y": 20.0},
                {"x": 0.0, "y": 20.0},
            ],
        }
        block = BlockState.model_validate(data)

        assert block.id == "block-001"
        assert block.object_type == "block"
        assert len(block.points) == 4
        assert block.points[0].x == 0.0
        assert block.points[0].y == 0.0
        assert block.points[2].x == 100.0
        assert block.points[2].y == 20.0


class TestGameUpdateModel:
    """Tests for GameUpdate model."""

    @pytest.fixture
    def full_update_json(self) -> dict:
        """Sample full game update from server."""
        return {
            "fullUpdate": True,
            "objectStates": {
                "player-1": {
                    "id": "player-1",
                    "objectType": "player",
                    "name": "Bot1",
                    "x": 100.0,
                    "y": 200.0,
                    "dx": 0.0,
                    "dy": 0.0,
                    "dir": 0.0,
                    "rad": 20.0,
                    "h": 100,
                    "dead": False,
                    "sht": False,
                    "jc": 0,
                    "ac": 4,
                },
                "block-1": {
                    "id": "block-1",
                    "objectType": "block",
                    "pts": [
                        {"x": 300.0, "y": 700.0},
                        {"x": 500.0, "y": 700.0},
                        {"x": 500.0, "y": 720.0},
                        {"x": 300.0, "y": 720.0},
                    ],
                },
            },
            "events": [{"type": "GameStart", "data": {}}],
        }

    def test_game_update_parsing(self, full_update_json: dict) -> None:
        """Test parsing full game update."""
        update = GameUpdate.model_validate(full_update_json)

        assert update.full_update is True
        assert "player-1" in update.object_states
        assert "block-1" in update.object_states
        assert len(update.events) == 1
        assert update.events[0].type == "GameStart"
        assert update.sim_time_ms is None  # the sample has none

    def test_game_update_with_destroyed_object(self) -> None:
        """Test game update with destroyed object (null value)."""
        data = {
            "fullUpdate": False,
            "objectStates": {
                "arrow-1": None,  # Destroyed
                "player-1": {
                    "id": "player-1",
                    "objectType": "player",
                    "name": "Test",
                    "x": 100.0,
                    "y": 200.0,
                    "dx": 0.0,
                    "dy": 0.0,
                    "dir": 0.0,
                    "rad": 20.0,
                    "h": 100,
                    "dead": False,
                    "sht": False,
                    "jc": 0,
                    "ac": 4,
                },
            },
            "events": [],
        }
        update = GameUpdate.model_validate(data)
        assert update.object_states["arrow-1"] is None
        assert update.object_states["player-1"] is not None


class TestGameStateModel:
    """Tests for GameState model and from_update method."""

    @pytest.fixture
    def game_update(self) -> GameUpdate:
        """Create a sample game update."""
        return GameUpdate.model_validate(
            {
                "fullUpdate": True,
                "objectStates": {
                    "player-1": {
                        "id": "player-1",
                        "objectType": "player",
                        "name": "Bot1",
                        "x": 100.0,
                        "y": 200.0,
                        "dx": 0.0,
                        "dy": 0.0,
                        "dir": 0.0,
                        "rad": 20.0,
                        "h": 100,
                        "dead": False,
                        "sht": False,
                        "jc": 0,
                        "ac": 4,
                    },
                    "player-2": {
                        "id": "player-2",
                        "objectType": "player",
                        "name": "Bot2",
                        "x": 700.0,
                        "y": 200.0,
                        "dx": 0.0,
                        "dy": 0.0,
                        "dir": 3.14,
                        "rad": 20.0,
                        "h": 50,
                        "dead": False,
                        "sht": False,
                        "jc": 0,
                        "ac": 2,
                    },
                    "arrow-1": {
                        "id": "arrow-1",
                        "objectType": "arrow",
                        "x": 400.0,
                        "y": 200.0,
                        "dx": 20.0,
                        "dy": 0.0,
                        "ag": False,
                    },
                    "block-1": {
                        "id": "block-1",
                        "objectType": "block",
                        "pts": [
                            {"x": 0.0, "y": 780.0},
                            {"x": 800.0, "y": 780.0},
                            {"x": 800.0, "y": 800.0},
                            {"x": 0.0, "y": 800.0},
                        ],
                    },
                },
                "events": [],
            }
        )

    def test_game_state_from_update(self, game_update: GameUpdate) -> None:
        """Test GameState.from_update creates typed objects."""
        state = GameState.from_update(game_update)

        assert len(state.players) == 2
        assert len(state.arrows) == 1
        assert len(state.blocks) == 1
        assert len(state.bullets) == 0

        # Verify typed access
        player1 = state.players["player-1"]
        assert isinstance(player1, PlayerState)
        assert player1.name == "Bot1"
        assert player1.health == 100

        arrow1 = state.arrows["arrow-1"]
        assert isinstance(arrow1, ArrowState)
        assert arrow1.dx == 20.0

    def test_game_state_without_sim_time(self, game_update: GameUpdate) -> None:
        state = GameState.from_update(game_update)
        assert state.sim_time_ms is None
        with pytest.raises(ValueError, match="no sim time"):
            state.require_sim_time_ms()

    def test_game_state_incremental_update(self, game_update: GameUpdate) -> None:
        """Test incremental update merges with existing state."""
        initial_state = GameState.from_update(game_update)

        # Incremental update: player moved, arrow destroyed
        incremental = GameUpdate.model_validate(
            {
                "fullUpdate": False,
                "objectStates": {
                    "player-1": {
                        "id": "player-1",
                        "objectType": "player",
                        "name": "Bot1",
                        "x": 150.0,  # Moved
                        "y": 200.0,
                        "dx": 10.0,
                        "dy": 0.0,
                        "dir": 0.0,
                        "rad": 20.0,
                        "h": 100,
                        "dead": False,
                        "sht": False,
                        "jc": 0,
                        "ac": 4,
                    },
                    "arrow-1": None,  # Destroyed
                },
                "simTimeMs": 1520,
                "events": [],
            }
        )

        new_state = GameState.from_update(incremental, existing_state=initial_state)

        # Player updated
        assert new_state.players["player-1"].x == 150.0
        assert new_state.players["player-1"].dx == 10.0

        # Player 2 still exists from previous state
        assert "player-2" in new_state.players

        # Arrow removed
        assert "arrow-1" not in new_state.arrows

        # The state is as of the update
        assert new_state.require_sim_time_ms() == 1520

        # Block still exists
        assert "block-1" in new_state.blocks

    def test_item_drops_updates_parse(self, game_update: GameUpdate) -> None:
        """A room with item drops sends items and bomb states, which bots ignore."""
        item = {
            "id": "item-1",
            "objectType": "item",
            "x": 100.0,
            "y": 300.0,
            "rad": 12.0,
            "kind": "bomb",
        }
        game_update.object_states["item-1"] = item
        state = GameState.from_update(game_update)
        assert set(state.players) == {"player-1", "player-2"}
        assert set(state.arrows) == {"arrow-1"}
        assert set(state.blocks) == {"block-1"}

        player = game_update.object_states["player-1"]
        arrow = game_update.object_states["arrow-1"]
        assert player is not None and arrow is not None
        updates = [
            {"item-1": item},
            {"item-1": None, "player-1": {**player, "itm": "bomb"}},
            {
                "player-1": {**player, "itm": "", "ac": 3},
                "arrow-1": {**arrow, "kind": "bomb"},
            },
            {"arrow-1": {**arrow, "kind": "", "ag": True}},
        ]
        for object_states in updates:
            update = GameUpdate.model_validate(
                {
                    "fullUpdate": False,
                    "objectStates": object_states,
                    "events": [
                        {
                            "type": "explosion",
                            "data": {"x": 400.0, "y": 200.0, "radius": 80.0},
                        }
                    ],
                }
            )
            state = GameState.from_update(update, existing_state=state)
        assert state.players["player-1"].arrow_count == 3
        assert state.arrows["arrow-1"].grounded

    @pytest.mark.parametrize("kind", ["bomb", "swap", "a kind of the future"])
    @pytest.mark.parametrize("effects", [{}, {"boots": 12500.0, "shield": 0}])
    def test_any_item_kind_and_effects_parse(
        self, game_update: GameUpdate, kind: str, effects: dict[str, float]
    ) -> None:
        """Bots read states with any kind of item and with active player items."""
        player = game_update.object_states["player-1"]
        arrow = game_update.object_states["arrow-1"]
        assert player is not None and arrow is not None
        player |= {"itm": kind, "fx": effects}
        arrow |= {"kind": kind}
        item = {"id": "item-1", "objectType": "item", "x": 1.0, "y": 2.0, "rad": 12.0}
        game_update.object_states["item-1"] = {**item, "kind": kind}

        state = GameState.from_update(game_update)
        assert set(state.players) == {"player-1", "player-2"}
        assert set(state.arrows) == {"arrow-1"}
        assert state.players["player-1"].x == player["x"]
        assert state.arrows["arrow-1"].x == arrow["x"]

    def test_get_player_by_name(self, game_update: GameUpdate) -> None:
        """Test finding player by name."""
        state = GameState.from_update(game_update)

        bot1 = state.get_player_by_name("Bot1")
        assert bot1 is not None
        assert bot1.id == "player-1"

        unknown = state.get_player_by_name("Unknown")
        assert unknown is None

    def test_get_living_players(self, game_update: GameUpdate) -> None:
        """Test getting living players."""
        state = GameState.from_update(game_update)
        living = state.get_living_players()
        assert len(living) == 2

        # Kill one player
        state.players["player-1"].dead = True
        living = state.get_living_players()
        assert len(living) == 1
        assert living[0].id == "player-2"

    def test_get_active_arrows(self, game_update: GameUpdate) -> None:
        """Test getting active arrows."""
        state = GameState.from_update(game_update)
        active = state.get_active_arrows()
        assert len(active) == 1

        # Destroy the arrow
        state.arrows["arrow-1"].destroyed = True
        active = state.get_active_arrows()
        assert len(active) == 0


class TestGameStateCrumble:
    """A crumbling platform is a block of the game state while it is there."""

    @staticmethod
    def crumble(*, gone: bool, goes_ms: int = 0) -> dict:
        return {
            "id": "crumble-1",
            "objectType": "crumble",
            "pts": [
                {"X": 340.0, "Y": 500.0},
                {"X": 460.0, "Y": 500.0},
                {"X": 460.0, "Y": 520.0},
                {"X": 340.0, "Y": 520.0},
            ],
            "gone": gone,
            "goesMs": goes_ms,
        }

    @staticmethod
    def update(*, full: bool, state: dict | None) -> GameUpdate:
        return GameUpdate.model_validate(
            {"fullUpdate": full, "objectStates": {"crumble-1": state}}
        )

    def test_full_update_has_it_while_solid(self) -> None:
        state = GameState.from_update(
            self.update(full=True, state=self.crumble(gone=False))
        )
        block = state.blocks["crumble-1"]
        assert isinstance(block, BlockState)
        assert block.bounds == (340.0, 500.0, 460.0, 520.0)

    def test_full_update_leaves_it_out_while_gone(self) -> None:
        state = GameState.from_update(
            self.update(full=True, state=self.crumble(gone=True))
        )
        assert "crumble-1" not in state.blocks

    def test_set_off_is_still_a_block(self) -> None:
        state = GameState.from_update(
            self.update(full=True, state=self.crumble(gone=False, goes_ms=1520))
        )
        assert "crumble-1" in state.blocks

    def test_other_updates_take_it_away_and_bring_it_back(self) -> None:
        state = GameState.from_update(
            self.update(full=True, state=self.crumble(gone=False))
        )
        state = GameState.from_update(
            self.update(full=False, state=self.crumble(gone=True)), existing_state=state
        )
        assert "crumble-1" not in state.blocks
        state = GameState.from_update(
            self.update(full=False, state=self.crumble(gone=False)),
            existing_state=state,
        )
        assert "crumble-1" in state.blocks

    def test_a_full_update_while_gone_replaces_the_block(self) -> None:
        state = GameState.from_update(
            self.update(full=True, state=self.crumble(gone=False))
        )
        state = GameState.from_update(
            self.update(full=True, state=self.crumble(gone=True)), existing_state=state
        )
        assert "crumble-1" not in state.blocks


class TestGameState:
    """The game state keeps items, hazards, room effects, lava and settings."""

    @staticmethod
    def full_update() -> dict:
        player = {
            **player_state("p1", x=100.0, y=200.0),
            "itm": "bomb",
            "fx": {"shield": 0, "boots": 9000},
            "clk": True,
            "team": 2,
        }
        return {
            "fullUpdate": True,
            "simTimeMs": 5000,
            "objectStates": {
                "p1": player,
                "a1": {
                    "id": "a1",
                    "objectType": "arrow",
                    "x": 300.0,
                    "y": 300.0,
                    "dx": 0.0,
                    "dy": 0.0,
                    "ag": True,
                    "own": "p1",
                    "kind": "mine",
                    "arm": True,
                    "rch": 0,
                    "bnc": 2,
                },
                "item-1": {
                    "id": "item-1",
                    "objectType": "item",
                    "x": 400.0,
                    "y": 380.0,
                    "rad": 12.0,
                    "kind": "shield",
                },
                "pad-1": {
                    "id": "pad-1",
                    "objectType": "jump_pad",
                    "x": 200.0,
                    "y": 740.0,
                    "w": 20.0,
                    "h": 20.0,
                },
                "spikes-1": {
                    "id": "spikes-1",
                    "objectType": "spikes",
                    "x": 220.0,
                    "y": 740.0,
                    "w": 20.0,
                    "h": 20.0,
                },
                "crumble-1": TestGameStateCrumble.crumble(gone=False, goes_ms=5400),
            },
            "roomEffects": {"lowgravity": 9280},
            "match": {
                "phase": "playing",
                "round": 1,
                "lava": {"startMs": 4000, "endMs": 24000, "fromY": 640, "toY": -40},
            },
            "settings": {
                "mapRotation": False,
                "suddenDeath": True,
                "itemDrops": True,
                "disabledFeatures": ["crumbling_platforms", "spikes"],
            },
        }

    def test_parses_new_objects(self) -> None:
        """AC1.5: a full update's items, hazards, room effects, lava and disabled
        features are in the state, and a later update without settings keeps
        the disabled features."""
        state = GameState.from_update(GameUpdate.model_validate(self.full_update()))

        player = state.players["p1"]
        assert player.item == "bomb"
        assert player.effects == {"shield": 0.0, "boots": 9000.0}
        assert player.cloaked is True
        assert player.team == 2
        arrow = state.arrows["a1"]
        assert (arrow.kind, arrow.armed, arrow.reach, arrow.bounces) == (
            "mine",
            True,
            0.0,
            2,
        )
        item = state.items["item-1"]
        assert (item.kind, item.x, item.y, item.radius) == ("shield", 400, 380, 12)
        pad = state.jump_pads["pad-1"]
        assert (pad.x, pad.y, pad.width, pad.height) == (200, 740, 20, 20)
        assert set(state.spikes) == {"spikes-1"}
        assert state.crumbles["crumble-1"].goes_ms == 5400
        assert state.crumbles["crumble-1"].set_off
        assert "crumble-1" in state.blocks
        assert state.room_effects == {"lowgravity": 9280.0}
        assert state.lava is not None
        assert (state.lava.start_ms, state.lava.end_ms) == (4000, 24000)
        assert (state.lava.from_y, state.lava.to_y) == (640, -40)
        assert state.disabled_features == ["crumbling_platforms", "spikes"]

        # A later update without settings, room effects or match keeps the disabled
        # features, and says that no room effect acts and there is no lava.
        later = GameUpdate.model_validate(
            {
                "fullUpdate": False,
                "objectStates": {"item-1": None, "spikes-1": None},
            }
        )
        state = GameState.from_update(later, existing_state=state)
        assert state.disabled_features == ["crumbling_platforms", "spikes"]
        assert state.items == {}
        assert state.spikes == {}
        assert set(state.jump_pads) == {"pad-1"}
        assert state.room_effects == {}
        assert state.lava is None

        # A full update without settings, as from GET /state, keeps them too.
        rest = GameUpdate.model_validate({"fullUpdate": True, "objectStates": {}})
        state = GameState.from_update(rest, existing_state=state)
        assert state.disabled_features == ["crumbling_platforms", "spikes"]

        # Settings without disabledFeatures turn every feature on again.
        settings = GameUpdate.model_validate(
            {
                "fullUpdate": True,
                "objectStates": {},
                "settings": {"mapRotation": False},
            }
        )
        state = GameState.from_update(settings, existing_state=state)
        assert state.disabled_features == []

    def test_state_without_new_keys_still_parses(self) -> None:
        """AC1.5: a state with none of the new keys parses, with their defaults."""
        update = GameUpdate.model_validate(
            {
                "fullUpdate": True,
                "objectStates": {
                    "p1": player_state("p1"),
                    "a1": {
                        "id": "a1",
                        "objectType": "arrow",
                        "x": 1.0,
                        "y": 2.0,
                        "dx": 0.0,
                        "dy": 0.0,
                        "ag": False,
                    },
                },
            }
        )
        state = GameState.from_update(update)
        player = state.players["p1"]
        assert (player.item, player.effects, player.cloaked) == ("", {}, False)
        arrow = state.arrows["a1"]
        assert (arrow.kind, arrow.armed, arrow.reach, arrow.bounces) == (
            "",
            False,
            0.0,
            0,
        )
        assert state.items == {}
        assert state.jump_pads == {}
        assert state.spikes == {}
        assert state.crumbles == {}
        assert state.room_effects == {}
        assert state.lava is None
        assert state.disabled_features == []

    def test_null_values_read_as_none(self) -> None:
        """The server may send null for an empty map or slot."""
        player = PlayerState.model_validate(
            {**player_state("p1"), "itm": None, "fx": None}
        )
        assert (player.item, player.effects) == ("", {})
        update = GameUpdate.model_validate(
            {
                "fullUpdate": True,
                "objectStates": {},
                "roomEffects": None,
                "settings": {"disabledFeatures": None},
            }
        )
        assert update.room_effects == {}
        assert update.settings is not None
        assert update.settings.disabled_features == []

    def test_taken_item_leaves_the_state(self) -> None:
        state = GameState.from_update(GameUpdate.model_validate(self.full_update()))
        taken = {
            **self.full_update()["objectStates"]["item-1"],
            "d": True,
        }
        update = GameUpdate.model_validate(
            {"fullUpdate": False, "objectStates": {"item-1": taken}}
        )
        state = GameState.from_update(update, existing_state=state)
        assert "item-1" not in state.items

    def test_gone_crumble_stays_a_crumble(self) -> None:
        crumble = TestGameStateCrumble.crumble(gone=True, goes_ms=5400)
        update = GameUpdate.model_validate(
            {"fullUpdate": True, "objectStates": {"crumble-1": crumble}}
        )
        state = GameState.from_update(update)
        assert "crumble-1" not in state.blocks
        assert state.crumbles["crumble-1"].gone
        assert not state.crumbles["crumble-1"].set_off


class TestLavaInfo:
    """The surface moves evenly from fromY to toY between the two times."""

    @pytest.mark.parametrize(
        ("now_ms", "risen", "surface"),
        [
            (0.0, False, 640.0),
            (4000.0, True, 640.0),
            (14000.0, True, 300.0),
            (24000.0, True, -40.0),
            (90000.0, True, -40.0),
        ],
    )
    def test_surface(self, now_ms: float, risen: bool, surface: float) -> None:
        lava = LavaInfo.model_validate(
            {"startMs": 4000, "endMs": 24000, "fromY": 640, "toY": -40}
        )
        assert lava.risen(now_ms) is risen
        assert lava.surface_y(now_ms) == pytest.approx(surface)


class TestHTTPAPIModels:
    """Tests for HTTP API request/response models."""

    def test_create_game_request_serialization(self) -> None:
        """Test CreateGameRequest serializes with correct aliases."""
        request = CreateGameRequest.model_validate(
            {
                "roomName": "Test Room",
                "playerName": "TestBot",
                "mapType": "default",
            }
        )
        data = request.model_dump(by_alias=True)
        assert data["roomName"] == "Test Room"
        assert data["playerName"] == "TestBot"
        assert data["mapType"] == "default"

    def test_create_game_response_parsing(self) -> None:
        """Test CreateGameResponse parsing from server JSON."""
        data = {
            "success": True,
            "roomId": "room-123",
            "roomCode": "ABC123",
            "roomName": "Test Room",
            "roomPassword": "secret-pass",
            "playerId": "player-456",
            "playerToken": "secret-token",
            "canvasSizeX": 800,
            "canvasSizeY": 800,
        }
        response = CreateGameResponse.model_validate(data)
        assert response.success is True
        assert response.room_id == "room-123"
        assert response.room_code == "ABC123"
        assert response.room_password == "secret-pass"
        assert response.player_id == "player-456"
        assert response.player_token == "secret-token"
        assert response.canvas_size_x == 800

    def test_join_game_request_serialization(self) -> None:
        """Test JoinGameRequest serializes correctly."""
        request = JoinGameRequest.model_validate(
            {
                "roomCode": "ABC123",
                "playerName": "Joiner",
                "roomPassword": "SECRET",
            }
        )
        data = request.model_dump(by_alias=True)
        assert data["roomCode"] == "ABC123"
        assert data["playerName"] == "Joiner"
        assert data["roomPassword"] == "SECRET"

    def test_bot_action_request(self) -> None:
        """Test BotActionRequest with multiple actions."""
        request = BotActionRequest.model_validate(
            {
                "actions": [
                    {"type": "key", "key": "W", "isDown": True},
                    {"type": "direction", "direction": 1.57},
                    {
                        "type": "click",
                        "x": 400.0,
                        "y": 300.0,
                        "isDown": True,
                        "button": 0,
                    },
                ]
            }
        )
        data = request.model_dump(by_alias=True)
        assert len(data["actions"]) == 3
        assert data["actions"][0]["key"] == "W"
        assert data["actions"][0]["isDown"] is True
        assert data["actions"][1]["direction"] == 1.57
        assert data["actions"][2]["button"] == 0


class TestWebSocketModels:
    """Tests for WebSocket message models."""

    def test_key_status_request_serialization(self) -> None:
        """Test KeyStatusRequest serializes with correct alias."""
        request = KeyStatusRequest.model_validate({"key": "W", "isDown": True})
        data = request.model_dump(by_alias=True)
        assert data["key"] == "W"
        assert data["isDown"] is True

    def test_player_click_request(self) -> None:
        """Test PlayerClickRequest serialization."""
        request = PlayerClickRequest.model_validate(
            {"x": 400.0, "y": 300.0, "isDown": True, "button": 0}
        )
        data = request.model_dump(by_alias=True)
        assert data["x"] == 400.0
        assert data["y"] == 300.0
        assert data["isDown"] is True
        assert data["button"] == 0

    def test_rejoin_game_request(self) -> None:
        """Test RejoinGameRequest serialization."""
        request = RejoinGameRequest.model_validate(
            {
                "roomId": "room-123",
                "playerId": "player-456",
                "playerToken": "token-789",
            }
        )
        data = request.model_dump(by_alias=True)
        assert data["roomId"] == "room-123"
        assert data["playerId"] == "player-456"
        assert data["playerToken"] == "token-789"

    def test_rejoin_game_response_parsing(self) -> None:
        """Test RejoinGameResponse parsing."""
        data = {
            "success": True,
            "roomName": "Test Room",
            "roomCode": "ABC123",
            "playerName": "Bot",
            "playerId": "player-123",
        }
        response = RejoinGameResponse.model_validate(data)
        assert response.success is True
        assert response.room_name == "Test Room"
        assert response.player_id == "player-123"

    def test_websocket_message(self) -> None:
        """Test WebSocketMessage structure."""
        message = WebSocketMessage(
            type="Key",
            payload={"key": "W", "isDown": True},
        )
        data = message.model_dump()
        assert data["type"] == "Key"
        assert data["payload"]["key"] == "W"

    def test_message_types_constants(self) -> None:
        """Test MessageTypes constants."""
        assert MessageTypes.KEY == "Key"
        assert MessageTypes.CLICK == "Click"
        assert MessageTypes.GAME_UPDATE == "GameUpdate"
        assert MessageTypes.REJOIN_GAME == "RejoinGame"


class TestConstants:
    """Tests for game constants."""

    def test_game_constants_values(self) -> None:
        """Test GameConstants has correct default values."""
        assert GAME_CONSTANTS.GRAVITY_METERS_PER_SEC2 == 20.0
        assert GAME_CONSTANTS.PLAYER_GRAVITY_METERS_PER_SEC2 == 35.0
        assert GAME_CONSTANTS.PLAYER_JUMP_SPEED_METERS_PER_SEC == 26.5
        assert GAME_CONSTANTS.PX_PER_METER == 20.0
        assert GAME_CONSTANTS.ROOM_SIZE_PIXELS_X == 800.0
        assert GAME_CONSTANTS.PLAYER_RADIUS == 20.0
        assert GAME_CONSTANTS.PLAYER_MAX_JUMPS == 2
        assert GAME_CONSTANTS.PLAYER_DASH_SPEED_METERS_PER_SEC == 30.0
        assert GAME_CONSTANTS.PLAYER_DASH_DURATION_SEC == 0.15
        assert GAME_CONSTANTS.PLAYER_DASH_COOLDOWN_SEC == 0.5
        assert GAME_CONSTANTS.PLAYER_CATCH_WINDOW_SEC == 0.15
        assert GAME_CONSTANTS.PLAYER_CATCH_COOLDOWN_SEC == 0.75
        assert GAME_CONSTANTS.PLAYER_STARTING_ARROWS == 4
        assert GAME_CONSTANTS.ARROW_MAX_POWER_TIME_SEC == 0.8
        assert GAME_CONSTANTS.ARROW_MIN_LAUNCH_SPEED_METERS_PER_SEC == 15.0
        assert GAME_CONSTANTS.ARROW_MAX_LAUNCH_SPEED_METERS_PER_SEC == 40.0
        assert GAME_CONSTANTS.ARROW_MAX_VELOCITY_METERS_PER_SEC == 40.0
        assert GAME_CONSTANTS.MAX_VELOCITY_METERS_PER_SEC == 30.0
        assert GAME_CONSTANTS.ARROW_OVERCHARGE_BREAK_SEC == 1.0
        assert GAME_CONSTANTS.ARROW_BREAK_COOLDOWN_SEC == 1.0

    def test_object_types_constants(self) -> None:
        """Test ObjectTypes constants."""
        assert ObjectTypes.PLAYER == "player"
        assert ObjectTypes.ARROW == "arrow"
        assert ObjectTypes.BLOCK == "block"
        assert ObjectTypes.BULLET == "bullet"

    def test_state_keys_constants(self) -> None:
        """Test StateKeys constants."""
        assert StateKeys.ID == "id"
        assert StateKeys.DIRECTION == "dir"
        assert StateKeys.HEALTH == "h"
        assert StateKeys.DEAD == "dead"
        assert StateKeys.ARROW_GROUNDED == "ag"

    def test_game_constants_instantiation(self) -> None:
        """Test GameConstants can be instantiated with custom values."""
        custom = GameConstants(GRAVITY_METERS_PER_SEC2=10.0)
        assert custom.GRAVITY_METERS_PER_SEC2 == 10.0
        # Other values remain default
        assert custom.PX_PER_METER == 20.0


class TestImports:
    """Tests to verify all imports work correctly."""

    def test_all_exports_importable(self) -> None:
        """Test all __all__ exports are importable."""
        from bot.models import __all__

        for name in __all__:
            # This will raise if import fails
            obj = getattr(__import__("bot.models", fromlist=[name]), name)
            assert obj is not None

    def test_direct_module_imports(self) -> None:
        """Test imports from specific modules work."""
        from bot.models.api import CreateGameRequest, JoinGameResponse
        from bot.models.base import BaseObjectState, Point
        from bot.models.constants import GAME_CONSTANTS, GameConstants
        from bot.models.game_objects import ArrowState, BlockState, PlayerState
        from bot.models.game_state import GameState, GameUpdate
        from bot.models.websocket import KeyStatusRequest, WebSocketMessage

        # All imports successful
        assert Point is not None
        assert BaseObjectState is not None
        assert PlayerState is not None
        assert ArrowState is not None
        assert BlockState is not None
        assert GameState is not None
        assert GameUpdate is not None
        assert CreateGameRequest is not None
        assert JoinGameResponse is not None
        assert KeyStatusRequest is not None
        assert WebSocketMessage is not None
        assert GAME_CONSTANTS is not None
        assert GameConstants is not None
