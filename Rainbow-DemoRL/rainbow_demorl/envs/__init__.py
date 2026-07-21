# This ensures environments are registered when the package is imported
import gymnasium as gym

from .maniskill import find_max_episode_steps_value as _maniskill_find_max_episode_steps_value
from .maniskill import make_envs as _maniskill_make_envs


def make_envs(args, run_name):
    if args.env_id.startswith("PyElastica"):
        from elastica_rl.envs.pyelastica.vector_env import make_envs as _pyelastica_make_envs
        return _pyelastica_make_envs(args, run_name)
    return _maniskill_make_envs(args, run_name)


def find_max_episode_steps_value(env):
    if isinstance(env, gym.vector.SyncVectorEnv):
        from elastica_rl.envs.pyelastica.vector_env import (
            find_max_episode_steps_value as _pyelastica_find_max_episode_steps_value,
        )
        return _pyelastica_find_max_episode_steps_value(env)
    return _maniskill_find_max_episode_steps_value(env)