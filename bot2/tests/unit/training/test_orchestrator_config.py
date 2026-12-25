"""Unit tests for OrchestratorConfig.

Tests cover:
- Default values
- Custom values
- Validation
- Properties
- Serialization (to_dict, from_dict, to_yaml, from_yaml)
- MetricsLoggerConfig
"""

from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest

from bot.config import PPOConfig, PPOCoreConfig
from bot.training.orchestrator_config import (
    MetricsLoggerConfig,
    OpponentSampling,
    OrchestratorConfig,
    TrainingGameConfig,
)


class TestOrchestratorConfig:
    """Startup validation of settings the stepped environment cannot honour."""

    def test_self_play_settings_round_trip(self) -> None:
        config = OrchestratorConfig.from_dict(
            {
                "opponent": "self_play",
                "init_model_id": "ppo_gen_000",
                "snapshot_interval": 1000,
                "opponent_sampling": {"latest": 0.6, "earlier": 0.4, "rule_based": 0},
            }
        )
        assert config.opponent_sampling == OpponentSampling(0.6, 0.4, 0)
        assert OrchestratorConfig.from_dict(config.to_dict()) == config

    def test_old_records_can_be_resumed(self) -> None:
        """#506: a run recorded with the removed arrow pickup reward off resumes as it
        was; one that was trained with it is refused."""
        config = OrchestratorConfig(seed=3, item_pickup_reward=0.1)
        record = {
            **config.to_dict(),
            "arrow_pickup_reward": 0.0,
            "arrow_pickup_reward_limit": 1,
            "arrow_pickup_reward_window_sec": 3.0,
        }
        assert OrchestratorConfig.from_record(record) == config
        with pytest.raises(ValueError, match="arrow_pickup_reward 0.05, a reward that"):
            OrchestratorConfig.from_record({**record, "arrow_pickup_reward": 0.05})

    def test_self_play_defaults(self) -> None:
        config = OrchestratorConfig(opponent="self_play")
        assert config.snapshot_interval == 500_000
        assert config.opponent_sampling == OpponentSampling(0.5, 0.3, 0.2)

    def test_opponent_model_id_accepted(self) -> None:
        config = OrchestratorConfig.from_dict({"opponent_model_id": "ppo_gen_003"})
        assert config.opponent_model_id == "ppo_gen_003"

    @pytest.mark.parametrize(
        ("settings", "message"),
        [
            (
                {"opponent": "self_play", "opponent_model_id": "ppo_gen_003"},
                "opponent_model_id names one fixed opponent",
            ),
            ({"snapshot_interval": 0}, "snapshot_interval must be at least 1"),
            (
                {"self_landing_penalty": 0.02},
                "self_landing_penalty must be at most 0",
            ),
            (
                {"arrows_held_cap": 0},
                "arrows_held_cap must be at least 1",
            ),
            (
                {"self_landing_radius_px": 0},
                "self_landing_radius_px must be greater than 0",
            ),
            (
                {"opponent_sampling": {"latest": 0.5, "earlier": 0.5}},
                "sum to 1",
            ),
            (
                {
                    "opponent_sampling": {
                        "latest": 1.2,
                        "earlier": -0.2,
                        "rule_based": 0,
                    }
                },
                "non-negative",
            ),
        ],
    )
    def test_invalid_self_play_settings_rejected(
        self, settings: dict[str, Any], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            OrchestratorConfig.from_dict(settings)

    def test_opponent_stage(self) -> None:
        assert OrchestratorConfig().opponent == "stationary"
        config = OrchestratorConfig.from_dict({"opponent": "rule_based"})
        assert config.opponent == "rule_based"
        assert OrchestratorConfig.from_dict(config.to_dict()).opponent == "rule_based"

    def test_unknown_opponent_rejected(self) -> None:
        with pytest.raises(ValueError, match="choose one of stationary, rule_based"):
            OrchestratorConfig.from_dict({"opponent": "ppo_gen_003"})

    @pytest.mark.parametrize("ticks", [0, 51])
    def test_ticks_per_step_out_of_range_rejected(self, ticks: int) -> None:
        with pytest.raises(ValueError, match="ticks_per_step"):
            OrchestratorConfig(ticks_per_step=ticks)

    @pytest.mark.parametrize(
        ("ticks", "steps"), [(4, 0), (4, -1), (4, 13), (10, 6), (50, 2)]
    )
    def test_decision_steps_bounds(self, ticks: int, steps: int) -> None:
        """AC1.7: 0 decision steps, or a decision past 50 ticks, is refused and
        named."""
        with pytest.raises(ValueError, match="decision_steps"):
            OrchestratorConfig.from_dict(
                {"ticks_per_step": ticks, "decision_steps": steps}
            )

    @pytest.mark.parametrize(("ticks", "steps"), [(4, 1), (4, 12), (10, 5), (50, 1)])
    def test_decision_steps_in_bounds(self, ticks: int, steps: int) -> None:
        config = OrchestratorConfig.from_dict(
            {"ticks_per_step": ticks, "decision_steps": steps}
        )
        assert config.decision_ticks == ticks * steps
        assert OrchestratorConfig.from_dict(config.to_dict()) == config

    def test_decision_steps_default(self) -> None:
        assert OrchestratorConfig().decision_steps == 1

    def test_negative_seed_rejected(self) -> None:
        with pytest.raises(ValueError, match="seed"):
            OrchestratorConfig(seed=-1)

    def test_old_flat_ppo_config_rejected(self) -> None:
        """A ppo_config in the in-repo PPO's flat format fails loudly."""
        with pytest.raises(ValueError, match="Extra inputs are not permitted"):
            OrchestratorConfig.from_dict({"ppo_config": {"num_steps": 2048}})

    @pytest.mark.parametrize("key", ["tick_multiplier", "max_kills"])
    def test_unused_game_config_keys_rejected(self, key: str) -> None:
        """Keys the stepped environment ignores fail instead of doing nothing."""
        with pytest.raises(ValueError, match=f"game_config sets {key}"):
            OrchestratorConfig.from_dict({"game_config": {"room_name": "T", key: 1}})

    @pytest.mark.parametrize(
        ("game_config", "field", "message"),
        [
            (
                {"map_type": "foundry", "map_types": ["default"]},
                "map_type and map_types",
                "set one of them",
            ),
            (
                {"disabled_features": ["jump_pads", "volcano"]},
                "disabled_features",
                "'volcano' is not a feature",
            ),
            ({"item_kinds": ["bomb"]}, "item_kinds", "needs item_drops"),
            ({"lava_delay_sec": 10}, "lava_delay_sec", "needs sudden_death"),
            (
                {"item_drops": True, "item_drop_interval_sec": 0},
                "item_drop_interval_sec",
                "greater than or equal to 1",
            ),
        ],
    )
    def test_room_settings_validation(
        self, game_config: dict[str, Any], field: str, message: str
    ) -> None:
        """AC1.2: room settings that break a rule are refused, naming the field."""
        with pytest.raises(ValueError) as error:
            OrchestratorConfig.from_dict(
                {"game_config": {"room_name": "T", **game_config}}
            )
        assert "game_config" in str(error.value)
        assert field in str(error.value)
        assert message in str(error.value)

    def test_room_settings_round_trip(self, tmp_path: Path) -> None:
        """Set room settings survive to_yaml and from_yaml; unset ones stay out of
        the file, and a lava delay of 0 is kept."""
        config = OrchestratorConfig.from_dict(
            {
                "game_config": {
                    "room_name": "T",
                    "map_types": ["foundry", "default"],
                    "item_drops": True,
                    "item_kinds": ["bomb", "shield"],
                    "item_drop_interval_sec": 2,
                    "sudden_death": True,
                    "lava_delay_sec": 0,
                    "disabled_features": ["spikes"],
                }
            }
        )
        path = tmp_path / "config.yaml"
        config.to_yaml(path)
        loaded = OrchestratorConfig.from_yaml(path)
        assert loaded.game_config.room_settings == config.game_config.room_settings
        assert loaded.game_config.room_settings.lava_delay_sec == 0

        plain = OrchestratorConfig().to_dict()["game_config"]
        assert not {"map_type", "map_types", "item_drops", "lava_delay_sec"} & set(
            plain
        )
        assert OrchestratorConfig().game_config.room_settings.maps == ("default",)

    def test_shipped_training_yaml_loads(self) -> None:
        path = Path(__file__).parents[3] / "config" / "training.yaml"
        config = OrchestratorConfig.from_yaml(path)
        assert config.ticks_per_step == 4
        assert config.opponent_model_id is None
        assert config.opponent == "stationary"
        assert config.eval_episodes == 100
        # Unset, so that each run keeps checkpoints in its own directory.
        assert config.checkpoint_dir is None
        assert config.ppo_config.training.device == "cpu"

    @pytest.mark.parametrize("checkpoint_dir", [None, ""])
    @pytest.mark.parametrize("registry_path", [None, ""])
    def test_empty_paths_mean_unset(
        self, checkpoint_dir: str | None, registry_path: str | None
    ) -> None:
        config = OrchestratorConfig.from_dict(
            {"checkpoint_dir": checkpoint_dir, "registry_path": registry_path}
        )

        assert config.checkpoint_dir is None
        assert config.registry_path == "./model_registry"


class TestOrchestratorConfigDefaults:
    """Tests for OrchestratorConfig default values."""

    def test_default_values(self) -> None:
        """Test OrchestratorConfig has correct defaults."""
        config = OrchestratorConfig()

        assert config.num_envs == 4
        assert config.game_server_url == "http://localhost:4000"
        assert config.total_timesteps == 1_000_000
        assert config.checkpoint_interval == 10_000
        assert config.checkpoint_dir is None
        assert config.resolved_checkpoint_dir == Path("./checkpoints")
        assert config.registry_path == "./model_registry"
        assert config.opponent_model_id is None
        assert config.ticks_per_step == 4
        assert config.max_episode_steps == 750
        assert config.log_interval == 2048
        assert config.eval_interval == 50_000
        assert config.eval_episodes == 100
        assert config.seed is None

    def test_default_game_config(self) -> None:
        """Test default game_config is TrainingGameConfig."""
        config = OrchestratorConfig()

        assert isinstance(config.game_config, TrainingGameConfig)

    def test_default_ppo_config(self) -> None:
        """Test default ppo_config is PPOConfig."""
        config = OrchestratorConfig()

        assert isinstance(config.ppo_config, PPOConfig)
        assert config.ppo_config.core.n_steps == 2048

    def test_default_metrics_config(self) -> None:
        """Test default metrics_config is MetricsLoggerConfig with defaults."""
        config = OrchestratorConfig()

        assert isinstance(config.metrics_config, MetricsLoggerConfig)
        assert config.metrics_config.enabled is True
        assert config.metrics_config.log_dir == "./metrics"
        assert config.metrics_config.enable_tensorboard is True
        assert config.metrics_config.enable_file is True
        assert config.metrics_config.file_format == "json"
        assert config.metrics_config.window_size == 100


class TestTrainingGameConfig:
    """Tests for the TrainingGameConfig dataclass."""

    def test_default_values(self) -> None:
        config = TrainingGameConfig(room_name="Test Room")
        assert config.room_name == "Test Room"
        # No map named means the default map
        assert config.map_type is None
        assert config.room_settings.maps == ("default",)
        assert config.max_game_duration_sec == 60
        assert config.disable_respawn_timer is True

    def test_custom_values(self) -> None:
        config = TrainingGameConfig(
            room_name="Custom Room",
            map_type="arena1",
            max_game_duration_sec=120,
            disable_respawn_timer=False,
        )
        assert config.room_name == "Custom Room"
        assert config.map_type == "arena1"
        assert config.max_game_duration_sec == 120
        assert config.disable_respawn_timer is False

    def test_equality(self) -> None:
        assert TrainingGameConfig(room_name="Room A") == TrainingGameConfig(
            room_name="Room A"
        )
        assert TrainingGameConfig(room_name="Room A") != TrainingGameConfig(
            room_name="Room B"
        )

    @pytest.mark.parametrize("key", ["tick_multiplier", "max_kills"])
    def test_has_no_unused_fields(self, key: str) -> None:
        """The keys from_dict rejects are not fields to set from code either."""
        assert key not in {f.name for f in fields(TrainingGameConfig)}


class TestMetricsLoggerConfig:
    """Tests for MetricsLoggerConfig."""

    def test_default_values(self) -> None:
        """Test MetricsLoggerConfig has correct defaults."""
        config = MetricsLoggerConfig()

        assert config.enabled is True
        assert config.log_dir == "./metrics"
        assert config.enable_tensorboard is True
        assert config.enable_file is True
        assert config.file_format == "json"
        assert config.window_size == 100

    def test_custom_values(self) -> None:
        """Test MetricsLoggerConfig with custom values."""
        config = MetricsLoggerConfig(
            enabled=False,
            log_dir="/custom/logs",
            enable_tensorboard=False,
            enable_file=True,
            file_format="csv",
            window_size=50,
        )

        assert config.enabled is False
        assert config.log_dir == "/custom/logs"
        assert config.enable_tensorboard is False
        assert config.enable_file is True
        assert config.file_format == "csv"
        assert config.window_size == 50

    def test_invalid_window_size_zero(self) -> None:
        """Test that window_size=0 raises ValueError."""
        with pytest.raises(ValueError, match="window_size must be at least 1"):
            MetricsLoggerConfig(window_size=0)

    def test_invalid_window_size_negative(self) -> None:
        """Test that negative window_size raises ValueError."""
        with pytest.raises(ValueError, match="window_size must be at least 1"):
            MetricsLoggerConfig(window_size=-1)

    def test_invalid_file_format(self) -> None:
        """Test that invalid file_format raises ValueError."""
        with pytest.raises(ValueError, match="file_format must be 'json' or 'csv'"):
            MetricsLoggerConfig(file_format="xml")  # ty: ignore[invalid-argument-type]


class TestOrchestratorConfigCustomValues:
    """Tests for OrchestratorConfig with custom values."""

    def test_custom_num_envs(self) -> None:
        """Test custom num_envs value."""
        config = OrchestratorConfig(num_envs=8)
        assert config.num_envs == 8

    def test_custom_total_timesteps(self) -> None:
        """Test custom total_timesteps value."""
        config = OrchestratorConfig(total_timesteps=500_000)
        assert config.total_timesteps == 500_000

    def test_custom_game_server_url(self) -> None:
        """Test custom game_server_url value."""
        config = OrchestratorConfig(game_server_url="http://192.168.1.100:4000")
        assert config.game_server_url == "http://192.168.1.100:4000"

    def test_custom_ppo_config(self) -> None:
        """Test custom ppo_config value."""
        ppo = PPOConfig(core=PPOCoreConfig(n_steps=1024, learning_rate=1e-4))
        config = OrchestratorConfig(ppo_config=ppo)

        assert config.ppo_config.core.n_steps == 1024
        assert config.ppo_config.core.learning_rate == 1e-4

    def test_custom_game_config(self) -> None:
        """Test custom game_config value."""
        game_cfg = TrainingGameConfig(
            room_name="CustomRoom",
            disable_respawn_timer=False,
            max_game_duration_sec=120,
        )
        config = OrchestratorConfig(game_config=game_cfg)

        assert config.game_config.room_name == "CustomRoom"
        assert config.game_config.disable_respawn_timer is False
        assert config.game_config.max_game_duration_sec == 120

    def test_custom_ticks_per_step(self) -> None:
        """Test custom ticks_per_step value and the episode limit it sets."""
        config = OrchestratorConfig(ticks_per_step=2)
        assert config.ticks_per_step == 2
        # 60 s of sim time at 40 ms per step
        assert config.max_episode_steps == 1500

    def test_custom_seed(self) -> None:
        """Test custom seed value."""
        config = OrchestratorConfig(seed=42)
        assert config.seed == 42

    def test_custom_checkpoint_settings(self) -> None:
        """Test custom checkpoint settings."""
        config = OrchestratorConfig(
            checkpoint_interval=5_000,
            checkpoint_dir="/custom/checkpoints",
        )
        assert config.checkpoint_interval == 5_000
        assert config.checkpoint_dir == "/custom/checkpoints"

    def test_custom_eval_settings(self) -> None:
        """Test custom evaluation settings."""
        config = OrchestratorConfig(
            eval_interval=25_000,
            eval_episodes=20,
        )
        assert config.eval_interval == 25_000
        assert config.eval_episodes == 20

    def test_custom_metrics_config(self) -> None:
        """Test custom metrics_config value."""
        metrics_cfg = MetricsLoggerConfig(
            enabled=True,
            log_dir="/custom/metrics",
            enable_tensorboard=True,
            enable_file=False,
            file_format="csv",
            window_size=200,
        )
        config = OrchestratorConfig(metrics_config=metrics_cfg)

        assert config.metrics_config.enabled is True
        assert config.metrics_config.log_dir == "/custom/metrics"
        assert config.metrics_config.enable_tensorboard is True
        assert config.metrics_config.enable_file is False
        assert config.metrics_config.file_format == "csv"
        assert config.metrics_config.window_size == 200


class TestOrchestratorConfigValidation:
    """Tests for OrchestratorConfig validation."""

    def test_invalid_num_envs_zero(self) -> None:
        """Test that num_envs=0 raises ValueError."""
        with pytest.raises(ValueError, match="num_envs must be at least 1"):
            OrchestratorConfig(num_envs=0)

    def test_invalid_num_envs_negative(self) -> None:
        """Test that negative num_envs raises ValueError."""
        with pytest.raises(ValueError, match="num_envs must be at least 1"):
            OrchestratorConfig(num_envs=-1)

    def test_invalid_total_timesteps_zero(self) -> None:
        """Test that total_timesteps=0 raises ValueError."""
        with pytest.raises(ValueError, match="total_timesteps must be at least 1"):
            OrchestratorConfig(total_timesteps=0)

    def test_invalid_total_timesteps_negative(self) -> None:
        """Test that negative total_timesteps raises ValueError."""
        with pytest.raises(ValueError, match="total_timesteps must be at least 1"):
            OrchestratorConfig(total_timesteps=-1)

    def test_invalid_checkpoint_interval_zero(self) -> None:
        """Test that checkpoint_interval=0 raises ValueError."""
        with pytest.raises(ValueError, match="checkpoint_interval must be at least 1"):
            OrchestratorConfig(checkpoint_interval=0)

    def test_invalid_log_interval_zero(self) -> None:
        """Test that log_interval=0 raises ValueError."""
        with pytest.raises(ValueError, match="log_interval must be at least 1"):
            OrchestratorConfig(log_interval=0)

    def test_invalid_eval_interval_zero(self) -> None:
        """Test that eval_interval=0 raises ValueError."""
        with pytest.raises(ValueError, match="eval_interval must be at least 1"):
            OrchestratorConfig(eval_interval=0)

    def test_invalid_eval_episodes_zero(self) -> None:
        """Test that eval_episodes=0 raises ValueError."""
        with pytest.raises(ValueError, match="eval_episodes must be at least 1"):
            OrchestratorConfig(eval_episodes=0)

    def test_valid_single_env(self) -> None:
        """Test that num_envs=1 is valid."""
        config = OrchestratorConfig(num_envs=1)
        assert config.num_envs == 1


class TestOrchestratorConfigProperties:
    """Tests for OrchestratorConfig computed properties."""

    def test_steps_per_rollout_default(self) -> None:
        """Test steps_per_rollout with default config."""
        config = OrchestratorConfig()

        # Default: 4 envs * 2048 steps = 8192
        assert config.steps_per_rollout == 4 * 2048

    def test_steps_per_rollout_custom(self) -> None:
        """Test steps_per_rollout with custom config."""
        ppo = PPOConfig(core=PPOCoreConfig(n_steps=512))
        config = OrchestratorConfig(num_envs=8, ppo_config=ppo)

        # 8 envs * 512 steps = 4096
        assert config.steps_per_rollout == 8 * 512

    def test_steps_per_rollout_single_env(self) -> None:
        """Test steps_per_rollout with single environment."""
        ppo = PPOConfig(core=PPOCoreConfig(n_steps=1024))
        config = OrchestratorConfig(num_envs=1, ppo_config=ppo)

        assert config.steps_per_rollout == 1024


class TestOrchestratorConfigSerialization:
    """Tests for OrchestratorConfig serialization methods."""

    def test_to_dict_default(self) -> None:
        """Test to_dict with default configuration."""
        config = OrchestratorConfig()
        data = config.to_dict()

        assert data["num_envs"] == 4
        assert data["total_timesteps"] == 1_000_000
        assert data["game_server_url"] == "http://localhost:4000"
        assert data["seed"] is None
        assert isinstance(data["ppo_config"], dict)
        assert isinstance(data["game_config"], dict)
        assert isinstance(data["metrics_config"], dict)
        assert data["metrics_config"]["enabled"] is True
        assert data["metrics_config"]["file_format"] == "json"

    def test_to_dict_custom(self) -> None:
        """Test to_dict with custom configuration."""
        ppo = PPOConfig(core=PPOCoreConfig(n_steps=512, learning_rate=1e-4))
        game = TrainingGameConfig(room_name="Test", disable_respawn_timer=False)
        config = OrchestratorConfig(
            num_envs=8,
            total_timesteps=500_000,
            ppo_config=ppo,
            game_config=game,
            seed=42,
        )
        data = config.to_dict()

        assert data["num_envs"] == 8
        assert data["total_timesteps"] == 500_000
        assert data["seed"] == 42
        assert data["ppo_config"]["core"]["n_steps"] == 512
        assert data["ppo_config"]["core"]["learning_rate"] == 1e-4
        assert data["game_config"]["room_name"] == "Test"
        assert data["game_config"]["disable_respawn_timer"] is False
        assert "tick_multiplier" not in data["game_config"]
        assert "max_kills" not in data["game_config"]

    def test_from_dict_default(self) -> None:
        """Test from_dict with minimal data."""
        data = {"num_envs": 8, "total_timesteps": 100_000}
        config = OrchestratorConfig.from_dict(data)

        assert config.num_envs == 8
        assert config.total_timesteps == 100_000
        # Defaults should be applied
        assert isinstance(config.ppo_config, PPOConfig)
        assert isinstance(config.game_config, TrainingGameConfig)
        assert isinstance(config.metrics_config, MetricsLoggerConfig)

    def test_from_dict_nested(self) -> None:
        """Test from_dict with nested config data."""
        data = {
            "num_envs": 4,
            "total_timesteps": 200_000,
            "ppo_config": {
                "core": {"n_steps": 1024, "learning_rate": 5e-4},
            },
            "game_config": {
                "room_name": "FromDict",
                "disable_respawn_timer": False,
            },
            "metrics_config": {
                "enabled": False,
                "log_dir": "/metrics/custom",
                "file_format": "csv",
                "window_size": 50,
            },
        }
        config = OrchestratorConfig.from_dict(data)

        assert config.num_envs == 4
        assert config.total_timesteps == 200_000
        assert config.ppo_config.core.n_steps == 1024
        assert config.ppo_config.core.learning_rate == 5e-4
        assert config.game_config.room_name == "FromDict"
        assert config.game_config.disable_respawn_timer is False
        assert config.metrics_config.enabled is False
        assert config.metrics_config.log_dir == "/metrics/custom"
        assert config.metrics_config.file_format == "csv"
        assert config.metrics_config.window_size == 50

    def test_roundtrip_to_dict_from_dict(self) -> None:
        """Test that to_dict -> from_dict preserves all values."""
        original = OrchestratorConfig(
            num_envs=16,
            total_timesteps=750_000,
            ppo_config=PPOConfig(core=PPOCoreConfig(n_steps=4096, gamma=0.98)),
            game_config=TrainingGameConfig(room_name="Roundtrip", map_type="arena"),
            metrics_config=MetricsLoggerConfig(
                enabled=True,
                log_dir="/custom/metrics",
                file_format="csv",
                window_size=150,
            ),
            seed=123,
            ticks_per_step=6,
        )

        data = original.to_dict()
        restored = OrchestratorConfig.from_dict(data)

        assert restored.num_envs == original.num_envs
        assert restored.total_timesteps == original.total_timesteps
        assert restored.seed == original.seed
        assert restored.ticks_per_step == 6
        assert restored.ppo_config.core.n_steps == original.ppo_config.core.n_steps
        assert restored.ppo_config.core.gamma == original.ppo_config.core.gamma
        assert restored.game_config.room_name == original.game_config.room_name
        assert restored.game_config.map_type == original.game_config.map_type
        assert restored.metrics_config.enabled == original.metrics_config.enabled
        assert restored.metrics_config.log_dir == original.metrics_config.log_dir
        assert (
            restored.metrics_config.file_format == original.metrics_config.file_format
        )
        assert (
            restored.metrics_config.window_size == original.metrics_config.window_size
        )


class TestOrchestratorConfigYamlSerialization:
    """Tests for YAML serialization methods."""

    def test_to_yaml_creates_file(self, tmp_path: Path) -> None:
        """Test to_yaml creates a YAML file."""
        config = OrchestratorConfig(num_envs=8)
        yaml_path = tmp_path / "config.yaml"

        config.to_yaml(yaml_path)

        assert yaml_path.exists()
        content = yaml_path.read_text()
        assert "num_envs: 8" in content

    def test_to_yaml_creates_parent_dirs(self, tmp_path: Path) -> None:
        """Test to_yaml creates parent directories if needed."""
        config = OrchestratorConfig()
        yaml_path = tmp_path / "subdir" / "nested" / "config.yaml"

        config.to_yaml(yaml_path)

        assert yaml_path.exists()

    def test_from_yaml_loads_file(self, tmp_path: Path) -> None:
        """Test from_yaml loads configuration from file."""
        yaml_content = """
num_envs: 12
total_timesteps: 300000
seed: 456
ppo_config:
  core:
    n_steps: 2048
    learning_rate: 0.0001
game_config:
  room_name: YamlTest
  disable_respawn_timer: false
"""
        yaml_path = tmp_path / "config.yaml"
        yaml_path.write_text(yaml_content)

        config = OrchestratorConfig.from_yaml(yaml_path)

        assert config.num_envs == 12
        assert config.total_timesteps == 300_000
        assert config.seed == 456
        assert config.ppo_config.core.n_steps == 2048
        assert config.ppo_config.core.learning_rate == 0.0001
        assert config.game_config.room_name == "YamlTest"
        assert config.game_config.disable_respawn_timer is False

    def test_from_yaml_file_not_found(self, tmp_path: Path) -> None:
        """Test from_yaml raises FileNotFoundError for missing file."""
        yaml_path = tmp_path / "nonexistent.yaml"

        with pytest.raises(FileNotFoundError):
            OrchestratorConfig.from_yaml(yaml_path)

    def test_roundtrip_yaml(self, tmp_path: Path) -> None:
        """Test roundtrip through YAML file preserves all values."""
        original = OrchestratorConfig(
            num_envs=6,
            total_timesteps=400_000,
            checkpoint_interval=5000,
            log_interval=1024,
            ppo_config=PPOConfig(
                core=PPOCoreConfig(
                    n_steps=512,
                    n_epochs=5,
                    clip_range=0.1,
                )
            ),
            game_config=TrainingGameConfig(
                room_name="YamlRoundtrip",
                disable_respawn_timer=False,
                max_game_duration_sec=90,
            ),
            seed=789,
        )

        yaml_path = tmp_path / "roundtrip.yaml"
        original.to_yaml(yaml_path)
        restored = OrchestratorConfig.from_yaml(yaml_path)

        assert restored.num_envs == original.num_envs
        assert restored.total_timesteps == original.total_timesteps
        assert restored.checkpoint_interval == original.checkpoint_interval
        assert restored.log_interval == original.log_interval
        assert restored.seed == original.seed
        assert restored.ppo_config.core.n_steps == original.ppo_config.core.n_steps
        assert restored.ppo_config.core.n_epochs == original.ppo_config.core.n_epochs
        assert (
            restored.ppo_config.core.clip_range == original.ppo_config.core.clip_range
        )
        assert restored.game_config.room_name == original.game_config.room_name
        assert restored.game_config.disable_respawn_timer is False
        assert (
            restored.game_config.max_game_duration_sec
            == original.game_config.max_game_duration_sec
        )
