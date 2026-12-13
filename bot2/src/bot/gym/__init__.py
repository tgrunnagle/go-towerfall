"""Environment module for TowerFall RL training.

This module provides the stepped vector environment, which trains on the
game server's stepped rooms through Stable-Baselines3's `VecEnv` interface,
with its reward function and episode termination rules. The server must run
with TRAINING_STEP_API_ENABLED=true.

Usage:
    from stable_baselines3 import PPO

    from bot.gym import RewardConfig, SteppedVecEnv

    env = SteppedVecEnv(
        num_envs=8,
        http_url="http://localhost:4000",
        seed=0,
        reward_config=RewardConfig(kill_reward=2.0),
    )
    model = PPO("MlpPolicy", env)
    model.learn(total_timesteps=100_000)
    env.close()
"""

from bot.gym.opponents import (
    OPPONENT_STAGES,
    Opponent,
    OpponentStage,
    RuleBasedOpponent,
    StationaryOpponent,
    VariedRuleBasedOpponent,
    make_opponent,
    stationary_opponent,
)
from bot.gym.reward import RewardConfig, RewardFunction, StandardRewardFunction
from bot.gym.stepped_env import (
    RoomStepError,
    SimTimeMismatchError,
    SteppedEnvError,
    SteppedVecEnv,
    TrainingStepAPIDisabledError,
)
from bot.gym.termination import TerminationConfig, TerminationTracker

__all__ = [
    "OPPONENT_STAGES",
    "Opponent",
    "OpponentStage",
    "RuleBasedOpponent",
    "StationaryOpponent",
    "VariedRuleBasedOpponent",
    "make_opponent",
    "RoomStepError",
    "SimTimeMismatchError",
    "SteppedEnvError",
    "SteppedVecEnv",
    "TrainingStepAPIDisabledError",
    "RewardConfig",
    "RewardFunction",
    "StandardRewardFunction",
    "stationary_opponent",
    "TerminationConfig",
    "TerminationTracker",
]
