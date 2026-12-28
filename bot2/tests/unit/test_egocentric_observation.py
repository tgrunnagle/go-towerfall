"""Unit tests for the egocentric observation builder."""

import math
import random
import time
from unittest.mock import patch

import numpy as np
import pytest

from bot.controls import Controls, Move, Shoot
from bot.models import (
    ARROW_ITEM_KINDS,
    ITEM_KINDS,
    ArrowState,
    BlockState,
    CrumbleState,
    GameState,
    ItemState,
    LavaInfo,
    PlayerState,
    TileState,
)
from bot.models.base import Point
from bot.observation.egocentric import (
    ARROW_FEATURES,
    ITEM_FEATURES,
    OWN_FEATURES,
    PLAYER_FEATURES,
    EgocentricObservationBuilder,
    EgocentricObservationConfig,
)

ROOM = 800


def make_player(
    player_id: str,
    x: float,
    y: float,
    *,
    direction: float = 0.0,
    dx: float = 0.0,
    dy: float = 0.0,
    shooting: bool = False,
    shooting_start_time: float | None = None,
    shot_cooldown_until: float | None = None,
    catching: bool = False,
    catch_cooldown_until: float | None = None,
    dead: bool = False,
    jump_count: int = 0,
    arrow_count: int = 4,
    dashing: bool = False,
    dash_cooldown_until: float | None = None,
    team: int | None = None,
    item: str = "",
    effects: dict[str, float] | None = None,
    cloaked: bool = False,
) -> PlayerState:
    return PlayerState(
        id=player_id,
        objectType="player",
        name=player_id,
        x=x,
        y=y,
        dx=dx,
        dy=dy,
        dir=direction,
        rad=20.0,
        h=100,
        dead=dead,
        sht=shooting,
        shooting_start_time=shooting_start_time,
        shot_cooldown_until=shot_cooldown_until,
        catching=catching,
        catch_cooldown_until=catch_cooldown_until,
        jc=jump_count,
        ac=arrow_count,
        dashing=dashing,
        dash_cooldown_until=dash_cooldown_until,
        team=team,
        item=item,
        effects=effects or {},
        cloaked=cloaked,
    )


def make_block(
    block_id: str, min_x: float, min_y: float, max_x: float, max_y: float
) -> BlockState:
    return BlockState(
        id=block_id,
        objectType="block",
        pts=[
            Point(X=min_x, Y=min_y),
            Point(X=max_x, Y=min_y),
            Point(X=max_x, Y=max_y),
            Point(X=min_x, Y=max_y),
        ],
    )


def make_arrow(
    arrow_id: str,
    x: float,
    y: float,
    dx: float,
    dy: float,
    owner: str | None,
    *,
    kind: str = "",
    armed: bool = False,
    reach: float = 0.0,
) -> ArrowState:
    return ArrowState(
        id=arrow_id,
        objectType="arrow",
        x=x,
        y=y,
        dx=dx,
        dy=dy,
        ag=False,
        owner_id=owner,
        kind=kind,
        armed=armed,
        reach=reach,
    )


def make_item(item_id: str, x: float, y: float, kind: str) -> ItemState:
    return ItemState(id=item_id, objectType="item", x=x, y=y, kind=kind)


def make_tile(tile_id: str, object_type: str, x: float, y: float) -> TileState:
    return TileState(id=tile_id, objectType=object_type, x=x, y=y, w=20.0, h=20.0)


def make_crumble(
    crumble_id: str,
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
    *,
    goes_ms: int = 0,
    gone: bool = False,
) -> CrumbleState:
    block = make_block(crumble_id, min_x, min_y, max_x, max_y)
    return CrumbleState(
        id=crumble_id,
        objectType="crumble",
        pts=block.points,
        gone=gone,
        goesMs=goes_ms,
    )


def make_state(
    players: list[PlayerState],
    arrows: list[ArrowState] | None = None,
    blocks: list[BlockState] | None = None,
    **extra: object,
) -> GameState:
    return GameState.model_validate(
        {
            "players": {p.id: p for p in players},
            "arrows": {a.id: a for a in arrows or []},
            "blocks": {b.id: b for b in blocks or []},
            "canvas_size_x": ROOM,
            "canvas_size_y": ROOM,
            **extra,
        }
    )


class Layout:
    """Offsets of the observation's sections for a config."""

    def __init__(self, config: EgocentricObservationConfig) -> None:
        self.config = config
        self.players = config.own_size
        self.arrows = self.players + config.max_other_players * config.per_player_size
        self.items = self.arrows + config.max_tracked_arrows * config.per_arrow_size
        self.map = self.items + config.max_tracked_items * config.per_item_size
        self.hazards = self.map + config.map_size

    def own(self, obs: np.ndarray, name: str) -> float:
        return float(obs[OWN_FEATURES.index(name)])

    def player(self, obs: np.ndarray, slot: int, name: str) -> float:
        start = self.players + slot * self.config.per_player_size
        return float(obs[start + PLAYER_FEATURES.index(name)])

    def arrow(self, obs: np.ndarray, slot: int, name: str) -> float:
        start = self.arrows + slot * self.config.per_arrow_size
        return float(obs[start + ARROW_FEATURES.index(name)])

    def item(self, obs: np.ndarray, slot: int, name: str) -> float:
        start = self.items + slot * self.config.per_item_size
        return float(obs[start + ITEM_FEATURES.index(name)])

    def patch(self, obs: np.ndarray) -> np.ndarray:
        n = self.config.patch_cells
        return obs[self.map : self.map + n * n].reshape(n, n)

    def hazards_patch(self, obs: np.ndarray) -> np.ndarray:
        n = self.config.patch_cells
        return obs[self.hazards : self.hazards + n * n].reshape(n, n)


OLD_OWN_SIZE = 24
OLD_PLAYER_SIZE = 19
OLD_ARROW_SIZE = 10
"""The sizes of the sections before items, hazards, lava, teams and cloaks."""


def old_positions(layout: Layout) -> list[int]:
    """Where each value of the 282-value observation of #280 is now, in its order:
    every section keeps its old features first, in their old order."""
    config = layout.config
    positions = list(range(OLD_OWN_SIZE))
    for slot in range(config.max_other_players):
        start = layout.players + slot * config.per_player_size
        positions += range(start, start + OLD_PLAYER_SIZE)
    for slot in range(config.max_tracked_arrows):
        start = layout.arrows + slot * config.per_arrow_size
        positions += range(start, start + OLD_ARROW_SIZE)
    positions += range(layout.map, layout.map + config.map_size)
    return positions


def enemy_positions(layout: Layout) -> list[int]:
    """Where the `enemy` value of each arrow slot is (#459)."""
    config = layout.config
    offset = ARROW_FEATURES.index("enemy")
    return [
        layout.arrows + slot * config.per_arrow_size + offset
        for slot in range(config.max_tracked_arrows)
    ]


def old_view_state() -> GameState:
    """A state with none of the new mechanics, whose views OLD_VIEWS records."""
    a = make_player(
        "A",
        200,
        600,
        direction=1.0,
        dx=150,
        shooting=True,
        shooting_start_time=500,
        shot_cooldown_until=1200,
        catch_cooldown_until=1900,
        arrow_count=3,
    )
    b = make_player(
        "B",
        650,
        250,
        direction=4.0,
        dy=-300,
        jump_count=1,
        dashing=True,
        dash_cooldown_until=1800,
        catching=True,
    )
    c = make_player("C", 30, 770, direction=2.5, dead=True, arrow_count=0)
    arrows = [
        make_arrow("x1", 300, 300, 400, -100, "A"),
        make_arrow("x2", 600, 200, -500, 50, "B"),
        make_arrow("x3", 790, 590, 0, 0, None),
    ]
    blocks = [
        make_block("blk", 0, 760, 800, 800),
        make_block("ledge", 560, 280, 720, 300),
        make_block("wall", 160, 480, 200, 640),
    ]
    return make_state([a, b, c], arrows, blocks)


OLD_VIEW_NOW_MS = 1500.0
OLD_VIEW_CONTROLS = Controls(
    move=Move.RIGHT, jump=True, dive=False, dash=True, shoot=Shoot.HOLD, aim=3
)

OLD_VIEWS: dict[str, list[float]] = {
    "A": [
        -0.5,
        0.5,
        0.25,
        0.0,
        0.841471,
        0.540302,
        0.0,
        1.0,
        1.0,
        0.2,
        0.0,
        0.0,
        0.533333,
        0.0,
        0.0,
        0.0,
        0.75,
        1.0,
        1.0,
        0.0,
        1.0,
        1.0,
        0.92388,
        0.382683,
        1.0,
        -0.2125,
        0.2125,
        0.0,
        0.0,
        0.598472,
        -0.801144,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.2125,
        1.0,
        -0.5375,
        -0.4375,
        0.0,
        -0.5,
        -0.756802,
        -0.653644,
        0.0,
        0.0,
        1.0,
        1.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.6,
        0.5,
        0.490057,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        -0.3625,
        -0.0125,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.256479,
        1.0,
        0.125,
        -0.375,
        0.4,
        -0.1,
        -0.242536,
        0.970142,
        0.0,
        1.0,
        0.279509,
        1.0,
        0.5,
        -0.5,
        -0.5,
        0.05,
        0.0995037,
        -0.995037,
        0.0,
        0.0,
        0.5,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    "B": [
        0.625,
        -0.375,
        0.0,
        -0.5,
        -0.756802,
        -0.653644,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.5,
        1.0,
        0.6,
        1.0,
        1.0,
        1.0,
        0.0,
        1.0,
        1.0,
        0.92388,
        0.382683,
        1.0,
        0.325,
        -0.45,
        0.0,
        0.0,
        0.598472,
        -0.801144,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.392508,
        1.0,
        0.5375,
        0.4375,
        0.25,
        0.0,
        0.841471,
        0.540302,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.75,
        0.0,
        0.533333,
        0.0,
        0.0,
        0.490057,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        -0.0625,
        -0.0625,
        -0.5,
        0.05,
        0.0995037,
        -0.995037,
        0.0,
        1.0,
        0.0625,
        1.0,
        -0.4375,
        0.0625,
        0.4,
        -0.1,
        -0.242536,
        0.970142,
        0.0,
        0.0,
        0.3125,
        1.0,
        0.175,
        0.425,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.325,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        0.0,
        0.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        0.0,
        0.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        0.0,
        0.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        0.0,
        0.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        0.0,
        0.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        0.0,
        0.0,
        -1.0,
        -1.0,
        -1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        -1.0,
        -1.0,
        0.0,
        0.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        0.0,
        0.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        0.0,
        0.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        0.0,
        0.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        0.0,
        0.0,
    ],
}
"""The 282 values that the builder of #280 gave for `old_view_state()` from each
player's view, at OLD_VIEW_NOW_MS with OLD_VIEW_CONTROLS, to 6 significant digits."""


@pytest.fixture
def builder() -> EgocentricObservationBuilder:
    return EgocentricObservationBuilder()


@pytest.fixture
def layout(builder: EgocentricObservationBuilder) -> Layout:
    return Layout(builder.config)


class TestEgocentricObservationConfig:
    """The observation size derives from the config."""

    def test_size_derived_from_config(self) -> None:
        config = EgocentricObservationConfig()
        assert config.total_size == (
            len(OWN_FEATURES)
            + 3 * len(PLAYER_FEATURES)
            + 8 * len(ARROW_FEATURES)
            + 2 * len(ITEM_FEATURES)
            + 2 * 11 * 11
        )
        smaller = EgocentricObservationConfig(
            max_other_players=1,
            max_tracked_arrows=2,
            max_tracked_items=1,
            patch_cells=5,
        )
        assert smaller.total_size == (
            len(OWN_FEATURES)
            + len(PLAYER_FEATURES)
            + 2 * len(ARROW_FEATURES)
            + len(ITEM_FEATURES)
            + 2 * 25
        )

    def test_section_sizes(self) -> None:
        assert len(OWN_FEATURES) == OLD_OWN_SIZE + len(ARROW_ITEM_KINDS) + 9
        assert len(PLAYER_FEATURES) == OLD_PLAYER_SIZE + 8
        assert len(ARROW_FEATURES) == OLD_ARROW_SIZE + len(ARROW_ITEM_KINDS) + 3
        assert ARROW_FEATURES[-1] == "enemy"
        assert len(ITEM_FEATURES) == 4 + len(ITEM_KINDS)
        assert (len(ARROW_ITEM_KINDS), len(ITEM_KINDS)) == (9, 16)
        for features in (OWN_FEATURES, PLAYER_FEATURES, ARROW_FEATURES, ITEM_FEATURES):
            assert len(set(features)) == len(features)

    def test_built_vector_matches_size(self) -> None:
        config = EgocentricObservationConfig(
            max_other_players=1,
            max_tracked_arrows=2,
            max_tracked_items=1,
            patch_cells=5,
        )
        builder = EgocentricObservationBuilder(config)
        obs = builder.build(make_state([make_player("a", 400, 400)]), "a", 0.0)
        assert obs.shape == (config.total_size,)
        assert obs.dtype == np.float32
        assert builder.observation_space().shape == (config.total_size,)

    def test_patch_cells_must_be_odd(self) -> None:
        with pytest.raises(ValueError, match="odd"):
            EgocentricObservationConfig(patch_cells=10)

    @pytest.mark.parametrize("cell_size_px", [0.0, -40.0])
    def test_cell_size_must_be_positive(self, cell_size_px: float) -> None:
        with pytest.raises(ValueError, match="cell_size_px must be positive"):
            EgocentricObservationConfig(cell_size_px=cell_size_px)


class TestEgocentricObservation:
    """The observation describes one player's surroundings."""

    def test_relative_and_angle_encoding(
        self, builder: EgocentricObservationBuilder, layout: Layout
    ) -> None:
        """AC2.1: aim as sine and cosine; opponents relative to the player."""
        me = make_player("me", 400, 400, direction=math.pi / 2)
        opponent = make_player("op", 500, 400)
        obs = builder.build(make_state([me, opponent]), "me", 0.0)

        assert layout.own(obs, "aim_sin") == pytest.approx(1.0)
        assert layout.own(obs, "aim_cos") == pytest.approx(0.0, abs=1e-6)
        assert layout.player(obs, 0, "rel_x") == pytest.approx(100 / 800)
        assert layout.player(obs, 0, "rel_y") == pytest.approx(0.0)
        assert layout.player(obs, 0, "present") == 1.0

    def test_charge_uses_supplied_time(
        self, builder: EgocentricObservationBuilder, layout: Layout
    ) -> None:
        """AC2.2: charge comes from the supplied time, not the wall clock."""
        me = make_player("me", 400, 400, shooting=True, shooting_start_time=1000.0)
        state = make_state([me])
        with patch.object(time, "time", return_value=1e9):
            obs = builder.build(state, "me", 1400.0)
        assert layout.own(obs, "charge") == pytest.approx(0.5)
        # Not shooting: no charge, whatever the time.
        idle = make_player("me", 400, 400, shooting_start_time=1000.0)
        obs = builder.build(make_state([idle]), "me", 1400.0)
        assert layout.own(obs, "charge") == 0.0

    @pytest.mark.parametrize(
        ("now_ms", "charge", "overcharge"),
        [
            (400.0, 0.5, 0.0),
            (800.0, 1.0, 0.0),
            (1300.0, 1.0, 0.5),
            (1800.0, 1.0, 1.0),
            (2800.0, 1.0, 1.0),
        ],
    )
    def test_overcharge_feature(
        self,
        builder: EgocentricObservationBuilder,
        layout: Layout,
        now_ms: float,
        charge: float,
        overcharge: float,
    ) -> None:
        """AC2.1: overcharge runs from full charge to the break."""
        me = make_player("me", 400, 400, shooting=True, shooting_start_time=0.0)
        obs = builder.build(make_state([me]), "me", now_ms)
        assert layout.own(obs, "charge") == pytest.approx(charge)
        assert layout.own(obs, "overcharge") == pytest.approx(overcharge)
        # Not shooting: no over-charge, whatever the time.
        idle = make_player("me", 400, 400, shooting_start_time=0.0)
        obs = builder.build(make_state([idle]), "me", now_ms)
        assert layout.own(obs, "overcharge") == 0.0

    @pytest.mark.parametrize(
        ("until", "now_ms", "cooldown"),
        [
            (5000.0, 3000.0, 1.0),
            (5000.0, 4000.0, 1.0),
            (5000.0, 4750.0, 0.25),
            (5000.0, 5000.0, 0.0),
            (5000.0, 6000.0, 0.0),
            (None, 4000.0, 0.0),
        ],
    )
    def test_cooldown_feature(
        self,
        builder: EgocentricObservationBuilder,
        layout: Layout,
        until: float | None,
        now_ms: float,
        cooldown: float,
    ) -> None:
        """AC2.2: cooldown is the time left until a new shot, as a fraction."""
        me = make_player("me", 400, 400, shot_cooldown_until=until)
        obs = builder.build(make_state([me]), "me", now_ms)
        assert layout.own(obs, "cooldown") == pytest.approx(cooldown)

    @pytest.mark.parametrize(
        ("until", "now_ms", "left"),
        [
            (5000.0, 4000.0, 1.0),
            (5000.0, 4500.0, 1.0),
            (5000.0, 4875.0, 0.25),
            (5000.0, 5000.0, 0.0),
            (5000.0, 6000.0, 0.0),
            (0.0, 6000.0, 0.0),
            (None, 4000.0, 0.0),
        ],
    )
    def test_dash_cooldown_feature(
        self,
        builder: EgocentricObservationBuilder,
        layout: Layout,
        until: float | None,
        now_ms: float,
        left: float,
    ) -> None:
        """AC1.3 of #225: the time left until a new dash, as a fraction of 0.5 s."""
        me = make_player("me", 400, 400, dash_cooldown_until=until)
        obs = builder.build(make_state([me]), "me", now_ms)
        assert layout.own(obs, "dash_cooldown") == pytest.approx(left)

    @pytest.mark.parametrize(
        ("jump_count", "dashing"), [(0, False), (1, False), (1, True), (2, True)]
    )
    def test_dash_and_commitment_features(
        self,
        builder: EgocentricObservationBuilder,
        layout: Layout,
        jump_count: int,
        dashing: bool,
    ) -> None:
        """AC1.3 of #225: an enemy's dash and commitment show, and the bot's own."""
        moving = make_player("a", 400, 400, jump_count=jump_count, dashing=dashing)
        still = make_player("b", 500, 400)
        state = make_state([moving, still])
        own_view = builder.build(state, "a", 0.0)
        assert layout.own(own_view, "jump_count") == jump_count / 2
        assert layout.own(own_view, "dashing") == float(dashing)
        assert layout.player(own_view, 0, "committed") == 0.0
        assert layout.player(own_view, 0, "dashing") == 0.0
        enemy_view = builder.build(state, "b", 0.0)
        assert layout.player(enemy_view, 0, "committed") == float(jump_count == 2)
        assert layout.player(enemy_view, 0, "dashing") == float(dashing)
        assert layout.own(enemy_view, "dashing") == 0.0

    @pytest.mark.parametrize(
        ("until", "now_ms", "left"),
        [
            (5000.0, 3000.0, 1.0),
            (5000.0, 4250.0, 1.0),
            (5000.0, 4700.0, 0.4),
            (5000.0, 5000.0, 0.0),
            (5000.0, 6000.0, 0.0),
            (None, 4000.0, 0.0),
        ],
    )
    def test_catch_cooldown_feature(
        self,
        builder: EgocentricObservationBuilder,
        layout: Layout,
        until: float | None,
        now_ms: float,
        left: float,
    ) -> None:
        """The time left until a new catch, as a fraction of 0.75 s."""
        me = make_player("me", 400, 400, catch_cooldown_until=until)
        obs = builder.build(make_state([me]), "me", now_ms)
        assert layout.own(obs, "catch_cooldown") == pytest.approx(left)

    def test_catch_windows_shown(
        self, builder: EgocentricObservationBuilder, layout: Layout
    ) -> None:
        """The bot sees its own catch window and each enemy's."""
        idle = make_player("idle", 400, 400)
        catcher = make_player("catcher", 500, 400, catching=True)
        other = make_player("other", 700, 400)
        state = make_state([idle, catcher, other])

        obs = builder.build(state, "idle", 0.0)
        assert layout.own(obs, "catching") == 0.0
        assert layout.player(obs, 0, "catching") == 1.0
        assert layout.player(obs, 1, "catching") == 0.0
        assert layout.player(obs, 2, "catching") == 0.0

        obs = builder.build(state, "catcher", 0.0)
        assert layout.own(obs, "catching") == 1.0
        assert layout.player(obs, 0, "catching") == 0.0

    def test_opponent_slot_matches_its_own_state(
        self, builder: EgocentricObservationBuilder, layout: Layout
    ) -> None:
        """AC1.1 of #280: an opponent's draw, arrows, cooldowns and air moves show
        as they do in its own view."""
        now_ms = 10_000.0
        opponent = make_player(
            "op",
            500,
            400,
            shooting=True,
            shooting_start_time=now_ms - 400,
            shot_cooldown_until=now_ms + 250,
            catch_cooldown_until=now_ms + 300,
            dash_cooldown_until=now_ms + 375,
            jump_count=1,
            arrow_count=2,
        )
        state = make_state([make_player("me", 400, 400), opponent])
        seen = builder.build(state, "me", now_ms)
        own = builder.build(state, "op", now_ms)

        expected = {
            "charge": 0.5,
            "arrow_count": 0.5,
            "cooldown": 0.25,
            "catch_cooldown": 0.4,
            "dash_cooldown": 0.75,
            "jump_count": 0.5,
        }
        for name, value in expected.items():
            assert layout.player(seen, 0, name) == pytest.approx(value), name
            assert layout.player(seen, 0, name) == layout.own(own, name), name
        # The player's own features stay its own.
        assert layout.own(seen, "charge") == 0.0
        assert layout.own(seen, "arrow_count") == 1.0

    @pytest.mark.parametrize("axis", ["x", "y"])
    @pytest.mark.parametrize("at_far_edge", [False, True])
    def test_positions_wrap_around_the_edge(
        self,
        builder: EgocentricObservationBuilder,
        layout: Layout,
        axis: str,
        at_far_edge: bool,
    ) -> None:
        """AC1.2 of #280: what is just across the edge is near, towards that edge.

        The room wraps 40 px past each edge, so 20 px inside one edge is 120 px
        from 20 px inside the other.
        """

        def at(along: float, across: float) -> tuple[float, float]:
            if at_far_edge:
                along = ROOM - along
            return (along, across) if axis == "x" else (across, along)

        towards_edge = 1.0 if at_far_edge else -1.0
        me = make_player("me", *at(20, 400))
        across_edge = make_player("across", *at(ROOM - 20, 400))
        inside = make_player("inside", *at(220, 400))
        arrows = [
            make_arrow("inside", *at(220, 400), 0.0, 100.0, "inside"),
            make_arrow("across", *at(ROOM - 20, 400), 0.0, 100.0, "me"),
        ]
        obs = builder.build(make_state([me, inside, across_edge], arrows), "me", 0.0)

        other_axis = "y" if axis == "x" else "x"
        diagonal = math.hypot(ROOM, ROOM)
        for read in (layout.player, layout.arrow):
            near, far = read(obs, 0, f"rel_{axis}"), read(obs, 1, f"rel_{axis}")
            assert near == pytest.approx(towards_edge * 120 / ROOM)
            assert far == pytest.approx(-towards_edge * 200 / ROOM)
            assert read(obs, 0, f"rel_{other_axis}") == pytest.approx(0.0)
            assert read(obs, 0, "distance") == pytest.approx(120 / diagonal)
            assert read(obs, 1, "distance") == pytest.approx(200 / diagonal)
        assert layout.arrow(obs, 0, "own") == 1.0

    @pytest.mark.parametrize("y", [300.0, 700.0])
    def test_local_patch_covers_full_room_height(
        self, builder: EgocentricObservationBuilder, layout: Layout, y: float
    ) -> None:
        """AC2.3: a block beneath the player is solid below the patch centre."""
        me = make_player("me", 400, y)
        floor = make_block(f"floor-{y}", 380, y + 20, 420, y + 60)
        obs = builder.build(make_state([me], blocks=[floor]), "me", 0.0)
        patch_grid = layout.patch(obs)
        centre = builder.config.patch_cells // 2
        assert patch_grid[centre + 1, centre] == 1.0
        assert patch_grid[centre, centre] == -1.0
        assert patch_grid[centre - 1, centre] == -1.0

    def test_patch_outside_room_is_zero(
        self, builder: EgocentricObservationBuilder, layout: Layout
    ) -> None:
        me = make_player("me", 20, 780)
        obs = builder.build(make_state([me]), "me", 0.0)
        patch_grid = layout.patch(obs)
        centre = builder.config.patch_cells // 2
        assert patch_grid[centre, centre] == -1.0
        assert patch_grid[centre, centre - 1] == 0.0  # left of the room
        assert patch_grid[centre + 1, centre] == 0.0  # below the room
        assert patch_grid[centre - 1, centre + 1] == -1.0

    def test_presence_flags(
        self, builder: EgocentricObservationBuilder, layout: Layout
    ) -> None:
        """AC2.4: one opponent in three slots: presence 1, 0, 0."""
        me = make_player("me", 400, 400)
        opponent = make_player("op", 100, 100)
        obs = builder.build(make_state([me, opponent]), "me", 0.0)
        assert builder.config.max_other_players == 3
        assert layout.player(obs, 0, "present") == 1.0
        assert layout.player(obs, 1, "present") == 0.0
        assert layout.player(obs, 2, "present") == 0.0
        # Empty slots are all zeros, arrow slots too.
        start = layout.players + builder.config.per_player_size
        assert not obs[start : layout.arrows].any()
        assert not obs[layout.arrows : layout.map].any()
        assert not obs[layout.hazards :].any()

    def test_viewpoint_is_symmetric(
        self, builder: EgocentricObservationBuilder
    ) -> None:
        """AC2.5: B's view equals A's view after exchanging A and B."""
        a = make_player(
            "A", 200, 600, direction=1.0, dx=150, shooting=True, shooting_start_time=500
        )
        b = make_player("B", 650, 250, direction=4.0, dy=-300, jump_count=1)
        arrows = [
            make_arrow("x1", 300, 300, 400, -100, "A"),
            make_arrow("x2", 600, 200, -500, 50, "B"),
        ]
        blocks = [
            make_block("blk", 0, 760, 800, 800),
            make_block("ledge", 560, 280, 720, 300),
        ]
        state = make_state([a, b], arrows, blocks)

        def as_id(player: PlayerState, new_id: str) -> PlayerState:
            return player.model_copy(update={"id": new_id, "name": new_id})

        def swap_owner(arrow: ArrowState) -> ArrowState:
            owner = {"A": "B", "B": "A"}[arrow.owner_id or ""]
            return arrow.model_copy(update={"owner_id": owner})

        exchanged = make_state(
            [as_id(b, "A"), as_id(a, "B")], [swap_owner(x) for x in arrows], blocks
        )
        np.testing.assert_array_equal(
            builder.build(state, "B", 1500.0), builder.build(exchanged, "A", 1500.0)
        )

    def test_size_and_bounds(self, builder: EgocentricObservationBuilder) -> None:
        """AC1.1 (#459): 581 values in [-1, 1] for 1,000 random valid states with
        items, effects, hazards, lava, teams and cloaks, and zeros in every slot
        that nothing fills."""
        config = EgocentricObservationConfig()
        assert config.total_size == 581
        layout = Layout(config)
        rng = random.Random(123)  # noqa: S311  seeded test data, not security-sensitive

        def maybe_until(now_ms: float) -> float:
            return rng.choice([0.0, now_ms + rng.uniform(-20000, 20000)])

        for n in range(1000):
            now_ms = rng.uniform(0, 1e7)
            players = [
                make_player(
                    f"p{i}",
                    rng.uniform(-40, ROOM + 40),
                    rng.uniform(-40, ROOM + 40),
                    direction=rng.uniform(-2 * math.pi, 4 * math.pi),
                    dx=rng.uniform(-1500, 1500),
                    dy=rng.uniform(-1500, 1500),
                    shooting=rng.random() < 0.5,
                    shooting_start_time=rng.choice(
                        [None, now_ms - rng.uniform(-1000, 10000)]
                    ),
                    shot_cooldown_until=rng.choice(
                        [None, now_ms + rng.uniform(-5000, 5000)]
                    ),
                    catching=rng.random() < 0.3,
                    catch_cooldown_until=rng.choice(
                        [None, now_ms + rng.uniform(-5000, 5000)]
                    ),
                    dead=rng.random() < 0.2,
                    jump_count=rng.randint(0, 3),
                    arrow_count=rng.randint(0, 4),
                    dashing=rng.random() < 0.3,
                    dash_cooldown_until=rng.choice(
                        [None, 0.0, now_ms + rng.uniform(-5000, 5000)]
                    ),
                    team=rng.choice([None, 1, 2]),
                    item=rng.choice(["", *ARROW_ITEM_KINDS, "unknown"]),
                    effects={
                        kind: maybe_until(now_ms)
                        for kind in rng.sample(
                            [
                                "shield",
                                "boots",
                                "magnet",
                                "cloak",
                                "giant",
                                "hotpotato",
                            ],
                            rng.randint(0, 6),
                        )
                    },
                    cloaked=rng.random() < 0.2,
                )
                for i in range(rng.randint(1, 6))
            ]
            arrows = [
                make_arrow(
                    f"s{n}-a{i}",
                    rng.uniform(-100, ROOM + 100),
                    rng.uniform(-100, ROOM + 100),
                    rng.uniform(-3000, 3000),
                    rng.uniform(-3000, 3000),
                    rng.choice([None, "p0", "p1"]),
                    kind=rng.choice(["", *ARROW_ITEM_KINDS]),
                    armed=rng.random() < 0.2,
                    reach=rng.choice([0.0, 200.0, rng.uniform(0, 500)]),
                )
                for i in range(rng.randint(0, 12))
            ]
            blocks = []
            for i in range(rng.randint(0, 10)):
                x0, y0 = rng.uniform(-50, ROOM), rng.uniform(-50, ROOM)
                blocks.append(
                    make_block(
                        f"s{n}-b{i}",
                        x0,
                        y0,
                        x0 + rng.uniform(1, 300),
                        y0 + rng.uniform(1, 300),
                    )
                )
            items = [
                make_item(
                    f"s{n}-i{i}",
                    rng.uniform(0, ROOM),
                    rng.uniform(0, ROOM),
                    rng.choice(ITEM_KINDS),
                )
                for i in range(rng.randint(0, 4))
            ]
            tiles = [
                make_tile(
                    f"s{n}-t{i}",
                    rng.choice(["jump_pad", "spikes"]),
                    rng.uniform(-40, ROOM),
                    rng.uniform(-40, ROOM),
                )
                for i in range(rng.randint(0, 8))
            ]
            crumbles = [
                make_crumble(
                    f"s{n}-c{i}",
                    x0 := rng.uniform(0, ROOM - 120),
                    y0 := rng.uniform(0, ROOM - 20),
                    x0 + 120,
                    y0 + 20,
                    goes_ms=rng.choice([0, int(now_ms) + 500]),
                    gone=rng.random() < 0.3,
                )
                for i in range(rng.randint(0, 3))
            ]
            lava = None
            if rng.random() < 0.5:
                start = now_ms + rng.uniform(-30000, 10000)
                lava = LavaInfo(startMs=start, endMs=start + 20000, fromY=640, toY=-40)
            previous = Controls(
                move=rng.choice(list(Move)),
                jump=rng.random() < 0.5,
                dive=rng.random() < 0.5,
                dash=rng.random() < 0.5,
                shoot=rng.choice(list(Shoot)),
                aim=rng.randrange(16),
            )
            state = make_state(
                players,
                arrows,
                blocks,
                items={i.id: i for i in items},
                jump_pads={t.id: t for t in tiles if t.object_type == "jump_pad"},
                spikes={t.id: t for t in tiles if t.object_type == "spikes"},
                crumbles={c.id: c for c in crumbles},
                room_effects=rng.choice(
                    [{}, {"lowgravity": now_ms + rng.uniform(-20000, 20000)}]
                ),
                lava=lava,
                disabled_features=rng.sample(
                    ["jump_pads", "spikes", "crumbling_platforms"], rng.randint(0, 3)
                ),
            )
            viewer = rng.choice(players).id
            obs = builder.build(state, viewer, now_ms, previous)
            assert obs.shape == (581,)
            assert np.isfinite(obs).all()
            assert obs.min() >= -1.0
            assert obs.max() <= 1.0
            filled = min(len(players) - 1, config.max_other_players)
            rest = layout.players + filled * config.per_player_size
            assert not obs[rest : layout.arrows].any()
            filled = min(len(arrows), config.max_tracked_arrows)
            rest = layout.arrows + filled * config.per_arrow_size
            assert not obs[rest : layout.items].any()
            filled = min(len(items), config.max_tracked_items)
            rest = layout.items + filled * config.per_item_size
            assert not obs[rest : layout.map].any()

    @pytest.mark.parametrize("viewer", ["A", "B"])
    def test_old_features_unchanged(
        self, builder: EgocentricObservationBuilder, layout: Layout, viewer: str
    ) -> None:
        """AC1.2: without items, effects, hazards, lava, teams or cloaks, the old
        values are where the old features are now, and every new value is 0 but
        `enemy` (#459 AC1.4), which marks every arrow but the viewer's own."""
        obs = builder.build(
            old_view_state(), viewer, OLD_VIEW_NOW_MS, OLD_VIEW_CONTROLS
        )
        positions = old_positions(layout)
        assert len(positions) == 282
        np.testing.assert_allclose(
            obs[positions], OLD_VIEWS[viewer], rtol=1e-5, atol=1e-6
        )
        enemy = enemy_positions(layout)
        new = np.ones(obs.shape, dtype=bool)
        new[positions] = False
        new[enemy] = False
        assert not obs[new].any()
        # Without teams every arrow but the viewer's own is an enemy's.
        for slot in range(builder.config.max_tracked_arrows):
            present = layout.arrow(obs, slot, "present")
            own = layout.arrow(obs, slot, "own")
            assert layout.arrow(obs, slot, "enemy") == present - own, slot
        # The other player's arrow and the ownerless one.
        assert sum(obs[enemy]) == 2

    def test_new_features(
        self, builder: EgocentricObservationBuilder, layout: Layout
    ) -> None:
        """AC1.3: an item held, a shield, boots, a teammate, an armed mine, an item
        to the right, spikes beside the player and lava below set their values."""
        now_ms = 10_000.0
        me = make_player(
            "me",
            410,
            410,
            team=1,
            item="bomb",
            effects={"shield": 0.0, "boots": now_ms + 4000},
        )
        mate = make_player("mate", 410, 300, team=1, item="mine", cloaked=True)
        enemy = make_player("enemy", 410, 100, team=2)
        mine = make_arrow("mine", 300, 410, 0.0, 0.0, "enemy", kind="mine", armed=True)
        item = make_item("item", 510, 410, "magnet")
        spikes = make_tile("spikes", "spikes", 450, 400)
        lava = LavaInfo(startMs=0, endMs=1, fromY=640, toY=610)
        state = make_state(
            [me, mate, enemy],
            [mine],
            items={"item": item},
            spikes={"spikes": spikes},
            lava=lava,
        )
        obs = builder.build(state, "me", now_ms)

        for kind in ARROW_ITEM_KINDS:
            assert layout.own(obs, f"item_{kind}") == float(kind == "bomb"), kind
        assert layout.own(obs, "shield") == 1.0
        assert layout.own(obs, "boots") == pytest.approx(0.5)
        for name in ("magnet", "cloak", "giant", "hotpotato", "low_gravity"):
            assert layout.own(obs, name) == 0.0, name
        assert layout.own(obs, "lava_active") == 1.0
        assert layout.own(obs, "lava_rel_y") == pytest.approx(200 / ROOM)

        # The nearer player is the teammate, cloaked and holding an item.
        assert layout.player(obs, 0, "teammate") == 1.0
        assert layout.player(obs, 0, "cloaked") == 1.0
        assert layout.player(obs, 0, "has_item") == 1.0
        assert layout.player(obs, 1, "teammate") == 0.0
        assert layout.player(obs, 1, "cloaked") == 0.0
        assert layout.player(obs, 1, "has_item") == 0.0

        for kind in ARROW_ITEM_KINDS:
            assert layout.arrow(obs, 0, f"kind_{kind}") == float(kind == "mine"), kind
        assert layout.arrow(obs, 0, "armed") == 1.0
        assert layout.arrow(obs, 0, "reach") == 0.0

        assert layout.item(obs, 0, "present") == 1.0
        assert layout.item(obs, 0, "rel_x") == pytest.approx(100 / ROOM)
        assert layout.item(obs, 0, "rel_y") == 0.0
        assert layout.item(obs, 0, "distance") == pytest.approx(
            100 / math.hypot(ROOM, ROOM)
        )
        for kind in ITEM_KINDS:
            assert layout.item(obs, 0, f"kind_{kind}") == float(kind == "magnet"), kind
        assert layout.item(obs, 1, "present") == 0.0

        hazards = layout.hazards_patch(obs)
        centre = builder.config.patch_cells // 2
        assert hazards[centre, centre + 1] == 1.0
        hazards[centre, centre + 1] = 0.0
        assert not hazards.any()

    def test_opponent_effects_and_reach(
        self, builder: EgocentricObservationBuilder, layout: Layout
    ) -> None:
        """Another player's shield and effects show as in its own view, and a
        black hole's reach as a fraction of the full reach."""
        now_ms = 10_000.0
        effects = {
            "shield": 0.0,
            "boots": now_ms + 2000,
            "magnet": now_ms + 2500,
            "giant": now_ms + 6000,
            "hotpotato": now_ms + 1500,
        }
        opponent = make_player("op", 500, 400, effects=effects)
        hole = make_arrow("hole", 420, 400, 0.0, 0.0, "op", kind="blackhole", reach=100)
        state = make_state([make_player("me", 400, 400), opponent], [hole])
        seen = builder.build(state, "me", now_ms)
        own = builder.build(state, "op", now_ms)
        expected = {
            "shield": 1.0,
            "boots": 0.25,
            "magnet": 0.5,
            "giant": 0.75,
            "hotpotato": 0.25,
        }
        for name, value in expected.items():
            assert layout.player(seen, 0, name) == pytest.approx(value), name
            assert layout.own(own, name) == pytest.approx(value), name
        assert layout.arrow(seen, 0, "kind_blackhole") == 1.0
        assert layout.arrow(seen, 0, "reach") == pytest.approx(0.5)

    def test_no_teammate_without_teams(
        self, builder: EgocentricObservationBuilder, layout: Layout
    ) -> None:
        state = make_state([make_player("me", 400, 400), make_player("op", 500, 400)])
        assert layout.player(builder.build(state, "me", 0.0), 0, "teammate") == 0.0
        state = make_state(
            [make_player("me", 400, 400, team=1), make_player("op", 500, 400)]
        )
        assert layout.player(builder.build(state, "me", 0.0), 0, "teammate") == 0.0

    @pytest.mark.parametrize(
        ("until", "now_ms", "left"),
        [(9000.0, 1000.0, 1.0), (9000.0, 5000.0, 0.5), (9000.0, 9500.0, 0.0)],
    )
    def test_low_gravity(
        self,
        builder: EgocentricObservationBuilder,
        layout: Layout,
        until: float,
        now_ms: float,
        left: float,
    ) -> None:
        state = make_state(
            [make_player("me", 400, 400)], room_effects={"lowgravity": until}
        )
        obs = builder.build(state, "me", now_ms)
        assert layout.own(obs, "low_gravity") == pytest.approx(left)

    @pytest.mark.parametrize(
        ("now_ms", "active", "rel_y"),
        [
            (3000.0, 0.0, 0.0),  # announced, not yet rising
            (4000.0, 1.0, 240 / ROOM),  # at fromY
            (14000.0, 1.0, -100 / ROOM),  # half way, above the player
            (40000.0, 1.0, -440 / ROOM),  # at toY
        ],
    )
    def test_lava(
        self,
        builder: EgocentricObservationBuilder,
        layout: Layout,
        now_ms: float,
        active: float,
        rel_y: float,
    ) -> None:
        lava = LavaInfo(startMs=4000, endMs=24000, fromY=640, toY=-40)
        state = make_state([make_player("me", 400, 400)], lava=lava)
        obs = builder.build(state, "me", now_ms)
        assert layout.own(obs, "lava_active") == active
        assert layout.own(obs, "lava_rel_y") == pytest.approx(rel_y)

    def test_items_nearest_first(
        self, builder: EgocentricObservationBuilder, layout: Layout
    ) -> None:
        """Items take the slots nearest first, by the wrapped distance."""
        items = {
            "far": make_item("far", 400, 100, "bomb"),
            "near": make_item("near", 400, 450, "shield"),
            "across": make_item("across", 790, 400, "lowgravity"),
        }
        state = make_state([make_player("me", 20, 400)], items=items)
        obs = builder.build(state, "me", 0.0)
        assert layout.item(obs, 0, "kind_lowgravity") == 1.0
        assert layout.item(obs, 0, "rel_x") == pytest.approx(-110 / ROOM)
        assert layout.item(obs, 1, "kind_shield") == 1.0

    def test_equally_near_items_do_not_depend_on_state_order(
        self, builder: EgocentricObservationBuilder, layout: Layout
    ) -> None:
        """Of two items as far away the left one comes first, whatever the order of
        the state, which follows the random IDs of the server."""
        left = make_item("left", 300, 400, "bomb")
        right = make_item("right", 500, 400, "shield")
        for items in ([left, right], [right, left]):
            state = make_state(
                [make_player("me", 400, 400)], items={item.id: item for item in items}
            )
            obs = builder.build(state, "me", 0.0)
            assert layout.item(obs, 0, "kind_bomb") == 1.0
            assert layout.item(obs, 1, "kind_shield") == 1.0

    def test_hazard_patch(
        self, builder: EgocentricObservationBuilder, layout: Layout
    ) -> None:
        """Spikes 1, a jump pad -1, a set-off crumbling platform 0.5; one not set off
        or gone is 0, and a solid one is in the occupancy patch."""
        me = make_player("me", 410, 410)
        state = make_state(
            [me],
            jump_pads={"pad": make_tile("pad", "jump_pad", 400, 440)},
            spikes={"spikes": make_tile("spikes", "spikes", 360, 400)},
            crumbles={
                "set-off": make_crumble("set-off", 400, 360, 440, 380, goes_ms=500),
                "idle": make_crumble("idle", 440, 360, 480, 380),
                "gone": make_crumble("gone", 360, 360, 400, 380, goes_ms=1, gone=True),
            },
        )
        obs = builder.build(state, "me", 0.0)
        hazards = layout.hazards_patch(obs)
        c = builder.config.patch_cells // 2
        assert hazards[c + 1, c] == -1.0
        assert hazards[c, c - 1] == 1.0
        assert hazards[c - 1, c] == 0.5
        assert hazards[c - 1, c + 1] == 0.0
        assert hazards[c - 1, c - 1] == 0.0
        assert np.count_nonzero(hazards) == 3

    def test_disabled_hazards(
        self, builder: EgocentricObservationBuilder, layout: Layout
    ) -> None:
        """AC1.4: a hazard that the settings turn off is 0 in the hazard patch, and a
        crumbling platform that is set off stays solid in the occupancy patch."""
        me = make_player("me", 410, 410)
        crumble = make_crumble("crumble", 400, 440, 440, 460, goes_ms=500)
        blocks = [make_block("crumble", 400, 440, 440, 460)]
        pad = make_tile("pad", "jump_pad", 360, 400)
        spikes = make_tile("spikes", "spikes", 450, 400)
        c = builder.config.patch_cells // 2

        def view(disabled: list[str]) -> tuple[np.ndarray, np.ndarray]:
            state = make_state(
                [me],
                blocks=blocks,
                jump_pads={"pad": pad},
                spikes={"spikes": spikes},
                crumbles={"crumble": crumble},
                disabled_features=disabled,
            )
            obs = builder.build(state, "me", 0.0)
            return layout.hazards_patch(obs), layout.patch(obs)

        hazard_patch, occupancy = view([])
        assert hazard_patch[c, c + 1] == 1.0
        assert hazard_patch[c, c - 1] == -1.0
        assert hazard_patch[c + 1, c] == 0.5
        assert occupancy[c + 1, c] == 1.0

        hazard_patch, _ = view(["spikes"])
        assert hazard_patch[c, c + 1] == 0.0
        assert hazard_patch[c, c - 1] == -1.0
        assert hazard_patch[c + 1, c] == 0.5

        hazard_patch, occupancy = view(["crumbling_platforms"])
        assert hazard_patch[c + 1, c] == 0.0
        assert occupancy[c + 1, c] == 1.0
        assert hazard_patch[c, c + 1] == 1.0

        hazard_patch, _ = view(["jump_pads"])
        assert hazard_patch[c, c - 1] == 0.0

        hazard_patch, occupancy = view(["jump_pads", "spikes", "crumbling_platforms"])
        assert not hazard_patch.any()
        assert occupancy[c + 1, c] == 1.0

    def test_previous_controls_encoded(
        self, builder: EgocentricObservationBuilder, layout: Layout
    ) -> None:
        me = make_player("me", 400, 400)
        previous = Controls(
            move=Move.LEFT, jump=True, dash=True, shoot=Shoot.HOLD, aim=4
        )
        obs = builder.build(make_state([me]), "me", 0.0, previous)
        assert layout.own(obs, "prev_move") == -1.0
        assert layout.own(obs, "prev_jump") == 1.0
        assert layout.own(obs, "prev_dive") == 0.0
        assert layout.own(obs, "prev_dash") == 1.0
        assert layout.own(obs, "prev_shoot") == 1.0
        assert layout.own(obs, "prev_aim_sin") == pytest.approx(1.0)
        assert layout.own(obs, "prev_aim_cos") == pytest.approx(0.0, abs=1e-6)

    @pytest.mark.parametrize(
        ("shoot", "value"),
        [(Shoot.RELEASE, 0.0), (Shoot.HOLD, 1.0), (Shoot.CANCEL, -1.0)],
    )
    def test_previous_shoot_encoded(
        self,
        builder: EgocentricObservationBuilder,
        layout: Layout,
        shoot: Shoot,
        value: float,
    ) -> None:
        state = make_state([make_player("me", 400, 400)])
        obs = builder.build(state, "me", 0.0, Controls(shoot=shoot))
        assert layout.own(obs, "prev_shoot") == value

    def test_arrows_relative_and_owned(
        self, builder: EgocentricObservationBuilder, layout: Layout
    ) -> None:
        me = make_player("me", 400, 400)
        near = make_arrow("near", 420, 400, 0.0, 500.0, "me")
        far = make_arrow("far", 100, 400, -500.0, 0.0, "other")
        destroyed = make_arrow("gone", 401, 400, 0.0, 0.0, "me").model_copy(
            update={"destroyed": True}
        )
        obs = builder.build(make_state([me], [far, near, destroyed]), "me", 0.0)
        assert layout.arrow(obs, 0, "present") == 1.0
        assert layout.arrow(obs, 0, "rel_x") == pytest.approx(20 / 800)
        assert layout.arrow(obs, 0, "own") == 1.0
        assert layout.arrow(obs, 0, "dir_sin") == pytest.approx(1.0)
        assert layout.arrow(obs, 1, "own") == 0.0
        assert layout.arrow(obs, 1, "dir_cos") == pytest.approx(-1.0)
        assert layout.arrow(obs, 2, "present") == 0.0

    def test_enemy_arrows(
        self, builder: EgocentricObservationBuilder, layout: Layout
    ) -> None:
        """#459 AC1.2: with teams, an opponent's arrow is an enemy's, and neither a
        teammate's nor the player's own is."""
        players = [
            make_player("me", 400, 400, team=1),
            make_player("mate", 400, 100, team=1),
            make_player("op", 400, 700, team=2),
        ]
        arrows = [
            make_arrow("mine", 410, 400, 500.0, 0.0, "me"),
            make_arrow("mates", 430, 400, 500.0, 0.0, "mate"),
            make_arrow("ops", 450, 400, 500.0, 0.0, "op"),
        ]
        obs = builder.build(make_state(players, arrows), "me", 0.0)
        # Nearest first: the own arrow, the teammate's, the opponent's.
        assert layout.arrow(obs, 0, "own") == 1.0
        assert layout.arrow(obs, 0, "enemy") == 0.0
        assert layout.arrow(obs, 1, "own") == 0.0
        assert layout.arrow(obs, 1, "enemy") == 0.0
        assert layout.arrow(obs, 2, "own") == 0.0
        assert layout.arrow(obs, 2, "enemy") == 1.0
        assert layout.arrow(obs, 3, "enemy") == 0.0

        # From the opponent's view, in the same order, the other team's two
        # arrows are enemies' and its own is not.
        seen = builder.build(make_state(players, arrows), "op", 0.0)
        assert [layout.arrow(seen, slot, "rel_x") for slot in range(3)] == [
            pytest.approx(10 / ROOM),
            pytest.approx(30 / ROOM),
            pytest.approx(50 / ROOM),
        ]
        assert [layout.arrow(seen, slot, "enemy") for slot in range(3)] == [
            1.0,
            1.0,
            0.0,
        ]
        assert layout.arrow(seen, 2, "own") == 1.0

    @pytest.mark.parametrize(
        ("own_team", "other_team"), [(None, None), (1, None), (None, 1)]
    )
    def test_enemy_arrow_without_teams(
        self,
        builder: EgocentricObservationBuilder,
        layout: Layout,
        own_team: int | None,
        other_team: int | None,
    ) -> None:
        """#459 AC1.3: without a shared team every other player's arrow is an
        enemy's, and so is an arrow whose owner is not in the state."""
        players = [
            make_player("me", 400, 400, team=own_team),
            make_player("op", 400, 700, team=other_team),
        ]
        arrows = [
            make_arrow("ops", 410, 400, 500.0, 0.0, "op"),
            make_arrow("gone", 430, 400, 500.0, 0.0, "left-the-room"),
            make_arrow("nobody", 450, 400, 500.0, 0.0, None),
            make_arrow("mine", 470, 400, 500.0, 0.0, "me"),
        ]
        obs = builder.build(make_state(players, arrows), "me", 0.0)
        assert [layout.arrow(obs, slot, "enemy") for slot in range(5)] == [
            1.0,
            1.0,
            1.0,
            0.0,
            0.0,
        ]

    def test_arrow_of_an_owner_who_left_is_an_enemys_in_a_team_room(
        self, builder: EgocentricObservationBuilder, layout: Layout
    ) -> None:
        """#459 AC1.3: the owner's team is unknown once it has left."""
        players = [make_player("me", 400, 400, team=1)]
        arrows = [make_arrow("gone", 410, 400, 500.0, 0.0, "left-the-room")]
        obs = builder.build(make_state(players, arrows), "me", 0.0)
        assert layout.arrow(obs, 0, "enemy") == 1.0

    def test_unknown_player_raises(self, builder: EgocentricObservationBuilder) -> None:
        with pytest.raises(ValueError, match="not found"):
            builder.build(make_state([make_player("a", 1, 1)]), "b", 0.0)
