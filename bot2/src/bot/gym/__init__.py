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

from bot.gym.model_opponent import ModelOpponent
from bot.gym.opponent_manager import (
    NoOpponent,
    OpponentProtocol,
    RuleBasedOpponent,
    create_opponent,
)
from bot.gym.reward import RewardConfig, RewardFunction, StandardRewardFunction
from bot.gym.stepped_env import (
    Opponent,
    RoomStepError,
    SimTimeMismatchError,
    SteppedEnvError,
    SteppedVecEnv,
    TrainingStepAPIDisabledError,
    stationary_opponent,
)
from bot.gym.termination import TerminationConfig, TerminationTracker
from bot.gym.towerfall_env import TowerfallEnv
from bot.gym.vectorized_env import VectorizedTowerfallEnv

__all__ = [
    "Opponent",
    "RoomStepError",
    "SimTimeMismatchError",
    "SteppedEnvError",
    "SteppedVecEnv",
    "TrainingStepAPIDisabledError",
    "stationary_opponent",
    "TowerfallEnv",
    "VectorizedTowerfallEnv",
    "RewardConfig",
    "RewardFunction",
    "StandardRewardFunction",
    "TerminationConfig",
    "TerminationTracker",
    "OpponentProtocol",
    "RuleBasedOpponent",
    "ModelOpponent",
    "NoOpponent",
    "create_opponent",
]

# Register with gymnasium
from gymnasium.envs.registration import register

register(
    id="Towerfall-v0",
    entry_point="bot.gym:TowerfallEnv",
    max_episode_steps=1000,
)
