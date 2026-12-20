"""Unit tests for a run's room settings (`RoomSettings`, #423)."""

from dataclasses import fields
from typing import Any

import pytest
from pydantic import ValidationError

from bot.models import ITEM_KINDS, RoomSettings
from bot.models.room_settings import ROOM_SETTING_FIELDS, STEPPED_ROOM_FEATURES
from bot.training.lineups.spec import LineupSpec
from bot.training.orchestrator_config import TrainingGameConfig


class TestRoomSettingsMaps:
    """Which map each room plays."""

    def test_default_map(self) -> None:
        settings = RoomSettings()
        assert settings.maps == ("default",)
        assert [settings.map_for(i) for i in range(3)] == ["default"] * 3

    def test_map_type_is_a_list_of_one(self) -> None:
        assert RoomSettings(map_type="keep").maps == ("keep",)

    def test_maps_round_robin_over_rooms(self) -> None:
        settings = RoomSettings(map_types=["foundry", "default", "keep"])
        assert [settings.map_for(i) for i in range(7)] == [
            "foundry",
            "default",
            "keep",
            "foundry",
            "default",
            "keep",
            "foundry",
        ]


class TestRoomSettingsCreateFields:
    """What the settings add to a create request."""

    def test_defaults_add_nothing(self) -> None:
        assert RoomSettings().create_fields() == {}
        assert RoomSettings(map_types=["foundry"]).create_fields() == {}

    def test_every_setting(self) -> None:
        settings = RoomSettings(
            item_drops=True,
            item_kinds=["bomb", "shield"],
            item_drop_interval_sec=2,
            sudden_death=True,
            lava_delay_sec=0,
            disabled_features=["spikes", "jump_pads"],
        )
        assert settings.create_fields() == {
            "itemDrops": True,
            "itemKinds": ["bomb", "shield"],
            "itemDropIntervalSec": 2,
            "suddenDeath": True,
            "lavaDelaySec": 0,
            "disabledFeatures": ["spikes", "jump_pads"],
        }

    def test_describe(self) -> None:
        assert RoomSettings().describe() == "maps default"
        settings = RoomSettings(
            map_types=["foundry", "default"],
            item_drops=True,
            item_drop_interval_sec=2,
            sudden_death=True,
            lava_delay_sec=10,
            disabled_features=["spikes"],
        )
        assert settings.describe() == (
            "maps foundry, default; item drops (every kind) every 2 s; "
            "sudden death after 10 s; off: spikes"
        )


class TestRoomSettingsValidation:
    """Settings that break a rule are refused, naming the field."""

    @pytest.mark.parametrize(
        ("values", "field", "message"),
        [
            (
                {"map_type": "keep", "map_types": ["foundry"]},
                "map_type and map_types",
                "set one of them",
            ),
            ({"map_types": []}, "map_types", "at least 1 item"),
            ({"map_type": ""}, "map_type", "at least 1 character"),
            ({"item_kinds": ["bomb"]}, "item_kinds", "needs item_drops"),
            (
                {"item_drops": True, "item_kinds": []},
                "item_kinds",
                "at least 1 item",
            ),
            (
                {"item_drops": True, "item_kinds": ["sword"]},
                "item_kinds",
                "'sword' is not an item kind",
            ),
            (
                {"item_drops": True, "item_kinds": ["bomb", "bomb"]},
                "item_kinds",
                "bomb listed more than once",
            ),
            (
                {"item_drop_interval_sec": 5},
                "item_drop_interval_sec",
                "needs item_drops",
            ),
            (
                {"item_drops": True, "item_drop_interval_sec": 0},
                "item_drop_interval_sec",
                "greater than or equal to 1",
            ),
            (
                {"item_drops": True, "item_drop_interval_sec": 61},
                "item_drop_interval_sec",
                "less than or equal to 60",
            ),
            ({"lava_delay_sec": 5}, "lava_delay_sec", "needs sudden_death"),
            (
                {"sudden_death": True, "lava_delay_sec": -1},
                "lava_delay_sec",
                "greater than or equal to 0",
            ),
            (
                {"sudden_death": True, "lava_delay_sec": 61},
                "lava_delay_sec",
                "less than or equal to 60",
            ),
            (
                {"disabled_features": ["awards"]},
                "disabled_features",
                "'awards' is not a feature of a stepped room",
            ),
            (
                {"disabled_features": ["spikes", "spikes"]},
                "disabled_features",
                "spikes listed more than once",
            ),
            ({"unknown": 1}, "unknown", "Extra inputs are not permitted"),
        ],
    )
    def test_refused(self, values: dict[str, Any], field: str, message: str) -> None:
        with pytest.raises(ValidationError) as error:
            RoomSettings.model_validate(values)
        assert field in str(error.value)
        assert message in str(error.value)

    @pytest.mark.parametrize(
        "values",
        [
            {"item_drops": True, "item_kinds": list(ITEM_KINDS)},
            {"item_drops": True, "item_drop_interval_sec": 60},
            {"sudden_death": True, "lava_delay_sec": 0},
            {"sudden_death": True, "lava_delay_sec": 60},
            {"disabled_features": list(STEPPED_ROOM_FEATURES)},
        ],
    )
    def test_accepted(self, values: dict[str, Any]) -> None:
        RoomSettings.model_validate(values)

    def test_round_trip(self) -> None:
        settings = RoomSettings(
            map_types=["foundry", "default"],
            item_drops=True,
            item_kinds=["mine"],
            sudden_death=True,
            lava_delay_sec=0,
            disabled_features=["crumbling_platforms"],
        )
        assert RoomSettings.model_validate(settings.model_dump()) == settings


class TestRoomSettingFields:
    """The configs that carry the settings flat carry every one of them."""

    def test_field_list_matches_the_model(self) -> None:
        assert set(ROOM_SETTING_FIELDS) == set(RoomSettings.model_fields)

    def test_game_config_carries_every_setting(self) -> None:
        config_fields = {f.name for f in fields(TrainingGameConfig)}
        assert set(ROOM_SETTING_FIELDS) <= config_fields

    def test_lineup_spec_carries_every_setting(self) -> None:
        assert set(ROOM_SETTING_FIELDS) <= set(LineupSpec.model_fields)

    def test_game_config_refuses_a_broken_setting_when_made(self) -> None:
        with pytest.raises(ValueError, match="game_config: lava_delay_sec needs"):
            TrainingGameConfig(room_name="T", lava_delay_sec=5)
