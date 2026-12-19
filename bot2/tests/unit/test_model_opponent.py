"""Unit tests for registry models as the stepped environment's opponent."""

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from bot.bots import RuleBasedBotConfig
from bot.bots.base_bot import BotAction
from bot.controls import (
    CONTROL_DIMS,
    Controls,
    Move,
    controls_in_effect,
    map_controls,
)
from bot.gym import SteppedVecEnv, TerminationConfig
from bot.gym.model_opponent import ModelOpponent
from bot.gym.opponents import RuleBasedOpponent
from bot.gym.stepped_env import bot_action_to_json
from bot.models import ArrowState, GameState, PlayerState
from bot.observation.egocentric import OWN_FEATURES, EgocentricObservationBuilder
from bot.training.opponent_pool import FrozenPolicies
from bot.training.registry import ModelRegistry
from tests.unit.fake_training_server import FakeTrainingServer, player_state
from tests.unit.registry_models import add_sb3_model


class ScriptedPolicy:
    """Plays scripted actions, the same for every env, and keeps what it saw."""

    def __init__(self, *script: list[int]) -> None:
        self.script = script
        self.observations: list[np.ndarray] = []
        self.deterministic: list[bool] = []

    def predict(
        self, observation: np.ndarray, *, deterministic: bool = False
    ) -> tuple[np.ndarray, Any]:
        action = self.script[len(self.observations) % len(self.script)]
        self.observations.append(observation.copy())
        self.deterministic.append(deterministic)
        return np.tile(np.array(action), (len(observation), 1)), None


def make_env(
    server: FakeTrainingServer, num_envs: int, opponent: ModelOpponent, **kwargs: Any
) -> SteppedVecEnv:
    return SteppedVecEnv(
        num_envs=num_envs,
        http_url="http://fake",
        transport=server.transport,
        seed=0,
        opponent=opponent,
        **kwargs,
    )


def idle(num_envs: int) -> np.ndarray:
    return np.zeros((num_envs, len(CONTROL_DIMS)), dtype=np.int64)


class TestModelOpponent:
    """A frozen policy plays the opponent player, from that player's view."""

    def test_events_come_from_model_controls(self) -> None:
        """AC1.1: each request's opponent events are the mapping of the
        model's controls, for the observation of the opponent."""
        # Hold right, jump and charge; flip left, dive, dash and release; catch.
        script = [[2, 1, 0, 0, 1, 0], [1, 0, 1, 1, 0, 8], [0, 0, 0, 0, 2, 4]]
        policy = ScriptedPolicy(*script)
        server = FakeTrainingServer()
        env = make_env(server, 2, ModelOpponent(lambda _: policy, lambda i, n: "m"))
        env.reset()

        builder = EgocentricObservationBuilder()
        in_effect, chosen = Controls(), Controls()
        sent: list[list[dict[str, Any]]] = []
        for action in script * 2:
            states = [env.game_state(i) for i in range(2)]
            expected_observations = [
                builder.build(
                    states[i],
                    env.opponent_id(i),
                    now_ms=env.sim_time_ms(i),
                    previous_controls=chosen,
                )
                for i in range(2)
            ]
            wanted = Controls.from_action(action)
            player = states[0].players[env.opponent_id(0)]
            expected = [
                bot_action_to_json(e)
                for e in map_controls(
                    in_effect, wanted, player, 800, 600, env.sim_time_ms(0)
                )
            ]
            env.step(idle(2))
            for room in range(2):
                entry = server.step_requests()[-1]["rooms"][room]
                events = entry.get("actions", {}).get(env.opponent_id(room), [])
                assert events == expected
            np.testing.assert_array_equal(
                policy.observations[-1], np.stack(expected_observations)
            )
            in_effect, chosen = controls_in_effect(wanted, player), wanted
            sent.append(expected)
        assert all(sent)
        assert policy.deterministic == [False] * 6
        env.close()

    def test_plays_at_model_decision_ticks(self) -> None:
        """AC2.2: a 12-tick model in rooms of 4 ticks per step sends events on
        server steps 1, 4 and 7 of an episode and on no other, and starts again
        from step 1 when the room's episode resets."""
        policy = ScriptedPolicy([2, 0, 0, 0, 0, 0])
        server = FakeTrainingServer()
        opponent = ModelOpponent(
            lambda _: policy, lambda i, n: "m", decision_ticks=lambda _: 12
        )
        env = make_env(
            server,
            2,
            opponent,
            ticks_per_step=4,
            termination_config=TerminationConfig(max_timesteps=9),
        )
        env.reset()
        for _ in range(18):
            env.step(idle(2))
        for room in range(2):
            received = server.rooms[room].received_actions
            assert len(received) == 18
            sent = [
                k + 1
                for k, actions in enumerate(received)
                if env.opponent_id(room) in actions
            ]
            # Two 9-step episodes: steps 1, 4 and 7 of each.
            assert sent == [1, 4, 7, 10, 13, 16]
            assert all(
                {"type": "key", "key": "D", "isDown": True}
                in received[k - 1][env.opponent_id(room)]
                for k in sent
            )
        # One forward pass per decision, for both rooms at once.
        assert len(policy.observations) == 6
        env.close()

    def test_rule_based_episodes_decide_every_step(self) -> None:
        """The rule-based bot is not held to a model's interval."""
        calls: list[int] = []

        class CountingRuleBased(RuleBasedOpponent):
            def decide(
                self,
                env_index: int,
                state: GameState,
                player_id: str,
                sim_time_ms: int,
            ) -> list[BotAction]:
                calls.append(env_index)
                return super().decide(env_index, state, player_id, sim_time_ms)

        opponent = ModelOpponent(
            lambda _: ScriptedPolicy([0] * 6),
            lambda i, n: None,
            CountingRuleBased(),
            decision_ticks=lambda _: 12,
        )
        env = make_env(FakeTrainingServer(), 2, opponent, ticks_per_step=4)
        env.reset()
        for _ in range(5):
            env.step(idle(2))
        assert len(calls) == 10
        env.close()

    def test_catch_waits_for_the_cooldown_in_sim_time(self) -> None:
        """The mapping gets each room's own sim time, not a shared one."""
        policy = ScriptedPolicy([0, 0, 0, 0, 2, 0])
        opponent = ModelOpponent(lambda _: policy, lambda i, n: "m")
        state = GameState(
            players={
                "me": PlayerState.model_validate(
                    player_state("me", direction=0.0, catch_cooldown_until=2000.0)
                ),
                "you": PlayerState.model_validate(player_state("you")),
            }
        )
        events = opponent([state] * 2, ["me"] * 2, [1999, 2000])
        assert events == [[], [("mouse_right", True, 200.0, 300.0)]]

    def test_observation_is_from_opponent_viewpoint(self) -> None:
        """AC1.2: it equals the agent's with the two players' roles exchanged."""

        def state(first: str, second: str) -> GameState:
            """`first` stands left, charging, and owns the arrow in flight."""
            return GameState(
                players={
                    first: PlayerState.model_validate(
                        player_state(
                            first,
                            x=150.0,
                            y=200.0,
                            dx=120.0,
                            direction=0.3,
                            shooting=True,
                            shooting_start_time=4000.0,
                            jump_count=1,
                            arrow_count=2,
                        )
                    ),
                    second: PlayerState.model_validate(
                        player_state(second, x=500.0, y=420.0, dy=-80.0, direction=2.0)
                    ),
                },
                arrows={
                    "a": ArrowState.model_validate(
                        {
                            "id": "a",
                            "objectType": "arrow",
                            "x": 300.0,
                            "y": 250.0,
                            "dx": 400.0,
                            "dy": 10.0,
                            "dir": 0.1,
                            "ag": False,
                            "d": False,
                            "own": first,
                        }
                    )
                },
            )

        policy = ScriptedPolicy([0, 0, 0, 0, 0, 0])
        opponent = ModelOpponent(lambda _: policy, lambda i, n: "m")
        opponent([state("opponent", "agent")], ["opponent"], [5000])
        agents = EgocentricObservationBuilder().build(
            state("agent", "opponent"), "agent", now_ms=5000.0
        )
        np.testing.assert_array_equal(policy.observations[0][0], agents)

    def test_opponent_weights_frozen(self, tmp_path: Path) -> None:
        """AC1.3: a PPO update changes the learner and not the opponent."""
        registry = ModelRegistry(tmp_path / "registry")
        model_id = add_sb3_model(registry, seed=1)
        policies = FrozenPolicies(registry, "cpu")
        env = make_env(
            FakeTrainingServer(), 2, ModelOpponent(policies, lambda i, n: model_id)
        )
        learner = PPO("MlpPolicy", env, n_steps=32, batch_size=32, device="cpu")
        before = {k: v.clone() for k, v in policies(model_id).state_dict().items()}
        learner_before = {k: v.clone() for k, v in learner.policy.state_dict().items()}

        learner.learn(64)

        after = policies(model_id).state_dict()
        assert all(torch.equal(before[k], after[k]) for k in before)
        assert not any(p.requires_grad for p in policies(model_id).parameters())
        assert any(
            not torch.equal(learner_before[k], v)
            for k, v in learner.policy.state_dict().items()
        )
        env.close()

    def test_one_forward_pass_per_snapshot(self) -> None:
        """AC1.4: 8 envs on 3 snapshots take 3 batched passes a step."""
        policies = {name: ScriptedPolicy([2, 0, 0, 0, 0, 0]) for name in "abc"}
        env = make_env(
            FakeTrainingServer(),
            8,
            ModelOpponent(policies.__getitem__, lambda i, n: "abc"[i % 3]),
        )
        env.reset()
        for step in range(1, 4):
            env.step(idle(8))
            assert [len(p.observations) for p in policies.values()] == [step] * 3
        assert [len(p.observations[0]) for p in policies.values()] == [3, 3, 2]
        env.close()

    def test_each_env_gets_its_own_row(self) -> None:
        """Interleaved between two models, each env's model sees that env's
        state and that env's player gets the controls it chose."""

        class AimByPosition:
            """Holds right, aiming at the bucket its row's x position gives."""

            def __init__(self) -> None:
                self.observations: list[np.ndarray] = []

            def predict(
                self, observation: np.ndarray, *, deterministic: bool = False
            ) -> tuple[np.ndarray, Any]:
                self.observations.append(observation.copy())
                x = observation[:, OWN_FEATURES.index("x")]
                aims = np.rint((x + 1) / 2 * 8).astype(int)
                return np.array([[2, 0, 0, 0, 0, aim] for aim in aims]), None

        policies = {name: AimByPosition() for name in "ab"}
        opponent = ModelOpponent(policies.__getitem__, lambda i, n: "ab"[i % 2])
        envs = range(6)
        # Env i's opponent stands at x = 100 (i + 1) in an 800 px room.
        states = [
            GameState(
                players={
                    f"me-{i}": PlayerState.model_validate(
                        player_state(f"me-{i}", x=100.0 * (i + 1))
                    ),
                    f"you-{i}": PlayerState.model_validate(player_state(f"you-{i}")),
                }
            )
            for i in envs
        ]
        player_ids = [f"me-{i}" for i in envs]
        sent = opponent(states, player_ids, [1000 + i for i in envs])

        builder = EgocentricObservationBuilder()
        for i in envs:
            wanted = Controls(move=Move.RIGHT, aim=i + 1)
            player = states[i].players[player_ids[i]]
            assert sent[i] == map_controls(
                Controls(), wanted, player, 800, 800, 1000.0 + i
            )
            np.testing.assert_array_equal(
                policies["ab"[i % 2]].observations[0][i // 2],
                builder.build(states[i], player_ids[i], now_ms=1000.0 + i),
            )
        assert len({str(events) for events in sent}) == len(envs)

    def test_model_chosen_anew_for_each_episode(self) -> None:
        """Only an env whose episode ended gets its next episode's opponent."""
        choices: list[tuple[int, int]] = []

        def choose(env_index: int, episode: int) -> str:
            choices.append((env_index, episode))
            return f"model-{env_index}-{episode}"

        server = FakeTrainingServer()
        policy = ScriptedPolicy([2, 0, 0, 0, 0, 0])
        opponent = ModelOpponent(lambda _: policy, choose)
        env = make_env(
            server, 2, opponent, termination_config=TerminationConfig.one_life(100)
        )
        env.reset()
        env.step(idle(2))
        server.kill_agent(1)
        env.step(idle(2))
        assert choices == [(0, 0), (1, 0), (1, 1)]
        assert [opponent.model_id(i) for i in range(2)] == ["model-0-0", "model-1-1"]
        # Env 0's model still holds right; env 1's starts from neutral controls.
        env.step(idle(2))
        prev_move = OWN_FEATURES.index("prev_move")
        assert [o[0][prev_move] for o in policy.observations[-2:]] == [1.0, 0.0]
        env.close()

    def test_envs_without_a_model_play_the_rule_based_bot(self) -> None:
        """The bot's events equal those of the rule-based opponent alone."""
        config = RuleBasedBotConfig(aim_error_deg=0.0)
        servers = FakeTrainingServer(), FakeTrainingServer()
        policy = ScriptedPolicy([0, 0, 0, 0, 0, 0])
        mixed = make_env(
            servers[0],
            2,
            ModelOpponent(
                lambda _: policy,
                lambda i, n: None if i else "m",
                RuleBasedOpponent(config),
            ),
        )
        alone = SteppedVecEnv(
            num_envs=2,
            http_url="http://fake",
            transport=servers[1].transport,
            seed=0,
            opponent=RuleBasedOpponent(config),
        )
        for env in (mixed, alone):
            env.reset()
            for _ in range(20):
                env.step(idle(2))
            env.close()
        sent = [
            [body["rooms"][1].get("actions") for body in server.step_requests()[1:]]
            for server in servers
        ]
        assert sent[0] == sent[1]
        assert any(sent[0])
        assert all(len(o) == 1 for o in policy.observations)

    def test_loading_a_policy_leaves_the_random_state_alone(
        self, tmp_path: Path
    ) -> None:
        """SB3 seeds torch with a loaded model's own seed, which would make the
        learner sample the same actions after every opponent it loads."""
        registry = ModelRegistry(tmp_path / "registry")
        for _ in range(2):
            add_sb3_model(registry, seed=5)
        samples = []
        for model_id in ("ppo_gen_000", "ppo_gen_001"):
            FrozenPolicies(registry, "cpu")(model_id)
            samples.append(torch.rand(4))
        assert not torch.equal(*samples)

    @pytest.mark.parametrize("envs", [1, 3])
    def test_usable_before_the_first_reset(self, envs: int) -> None:
        opponent = ModelOpponent(
            lambda _: ScriptedPolicy([2, 0, 0, 0, 0, 0]), lambda i, n: "m"
        )
        state = GameState(
            players={p: PlayerState.model_validate(player_state(p)) for p in "ab"}
        )
        events = opponent([state] * envs, ["a"] * envs, [0] * envs)
        assert Counter(("d", True) in e for e in events) == {True: envs}
