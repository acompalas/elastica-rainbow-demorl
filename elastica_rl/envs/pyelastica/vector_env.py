# vector_env.py

import functools  # CHANGED: needed for picklable env-construction callables
import numpy as np
import torch
import gymnasium as gym

from .registry import get_pyelastica_env_spec


class TorchVectorEnvWrapper:
    def __init__(self, vector_env, device):  # CHANGED: param renamed sync_vector_env->vector_env, no longer Sync-specific
        self._env = gym.wrappers.RecordEpisodeStatistics(vector_env)
        self.device = device
        self.num_envs = vector_env.num_envs
        self.single_observation_space = vector_env.single_observation_space
        self.single_action_space = vector_env.single_action_space

    def reset(self, *, seed=None, options=None):
        obs, infos = self._env.reset(seed=seed, options=options)
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        return obs, infos

    def step(self, actions):
        actions_np = actions.detach().cpu().numpy()
        obs, reward, terminated, truncated, infos = self._env.step(actions_np)

        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        reward = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
        terminated = torch.as_tensor(terminated, dtype=torch.bool, device=self.device)
        truncated = torch.as_tensor(truncated, dtype=torch.bool, device=self.device)
        infos = self._convert_infos(infos)

        return obs, reward, terminated, truncated, infos

    def _convert_infos(self, infos):
        infos = dict(infos)

        if "final_observation" in infos:
            mask = infos["_final_observation"]
            final_obs = np.zeros(
                (self.num_envs, *self.single_observation_space.shape), dtype=np.float32
            )
            for i, ended in enumerate(mask):
                if ended:
                    final_obs[i] = infos["final_observation"][i]
            infos["final_observation"] = torch.as_tensor(
                final_obs, dtype=torch.float32, device=self.device
            )

        if "episode" in infos:
            done_mask = torch.as_tensor(infos["_episode"], dtype=torch.bool, device=self.device)
            episode_stats = {
                k: torch.as_tensor(v, device=self.device) for k, v in infos["episode"].items()
            }
            infos["final_info"] = {"episode": episode_stats}
            infos["_final_info"] = done_mask
            del infos["episode"]
            del infos["_episode"]

        return infos

    def close(self):
        self._env.close()


def make_envs(args, run_name):
    env_class, base_kwargs = get_pyelastica_env_spec(args.env_id)
    device = torch.device("cuda:0" if torch.cuda.is_available() and args.cuda else "cpu")

    train_kwargs = {**base_kwargs, "COLLECT_DATA_FOR_POSTPROCESSING": False}
    eval_kwargs = {**base_kwargs, "COLLECT_DATA_FOR_POSTPROCESSING": True}
    num_eval_envs = getattr(args, "num_eval_envs", 1)

    train_factory = functools.partial(env_class, **train_kwargs)
    eval_factory = functools.partial(env_class, **eval_kwargs)

    train_vec = gym.vector.AsyncVectorEnv(
        [train_factory for _ in range(args.num_envs)], context="spawn"
    )
    eval_vec = gym.vector.AsyncVectorEnv(
        [eval_factory for _ in range(num_eval_envs)], context="spawn"
    )

    # CHANGED: total_learning_steps computed here from base_kwargs directly
    # (same formula PyElasticaEnv.__init__ uses) and attached to each
    # RecordEpisodeStatistics wrapper as a plain attribute. AsyncVectorEnv's
    # actual PyElasticaEnv instances live in separate subprocesses, so they
    # can't be introspected from this process the way SyncVectorEnv's could.
    total_steps = int(base_kwargs["final_time"] / base_kwargs["sim_dt"])
    total_learning_steps = int(total_steps / base_kwargs["num_steps_per_update"])

    envs = TorchVectorEnvWrapper(train_vec, device)
    envs._env.total_learning_steps = total_learning_steps
    eval_envs = TorchVectorEnvWrapper(eval_vec, device)
    eval_envs._env.total_learning_steps = total_learning_steps

    env_kwargs = base_kwargs
    return envs, eval_envs, env_kwargs


def find_max_episode_steps_value(env):
    # `env` is envs._env (the RecordEpisodeStatistics wrapper); make_envs
    # attaches total_learning_steps directly onto it above, since
    # AsyncVectorEnv's sub-envs can't be reached into from this process.
    return env.total_learning_steps