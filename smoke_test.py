"""
Standalone smoke test for elastica_rl's PyElastica vector env wrapper.
No Rainbow-DemoRL training loop involved — just confirms make_envs() /
TorchVectorEnvWrapper produce the shapes, dtypes, and device that
online_trainer.py will expect once we wire this into train.py.
"""

import types
import torch

from elastica_rl.envs.pyelastica.vector_env import make_envs, find_max_episode_steps_value

args = types.SimpleNamespace(
    env_id="PyElastica-Case1-v0",
    num_envs=2,
    num_eval_envs=1,
    device="cuda" if torch.cuda.is_available() else "cpu",
)

print(f"Building envs on device: {args.device}")
envs, eval_envs, env_kwargs = make_envs(args, run_name="smoke_test")

print("single_observation_space:", envs.single_observation_space)
print("single_action_space:", envs.single_action_space)

obs, info = envs.reset()
print(f"\nreset() -> obs shape {tuple(obs.shape)}, dtype {obs.dtype}, device {obs.device}")
assert obs.shape == (args.num_envs, *envs.single_observation_space.shape)
assert obs.dtype == torch.float32
assert obs.device.type == args.device

action_dim = envs.single_action_space.shape[0]
print(f"\nStepping 5 times with random actions (action_dim={action_dim})...")

for i in range(5):
    actions = (torch.rand(args.num_envs, action_dim, device=args.device) - 0.5) * 2  # uniform [-1, 1]
    obs, reward, terminated, truncated, infos = envs.step(actions)

    assert obs.shape == (args.num_envs, *envs.single_observation_space.shape)
    assert obs.dtype == torch.float32 and obs.device.type == args.device
    assert reward.shape == (args.num_envs,) and reward.dtype == torch.float32
    assert terminated.shape == (args.num_envs,) and terminated.dtype == torch.bool
    assert truncated.shape == (args.num_envs,) and truncated.dtype == torch.bool

    print(
        f"  step {i}: reward={reward.tolist()}, "
        f"terminated={terminated.tolist()}, truncated={truncated.tolist()}, "
        f"infos_keys={list(infos.keys())}"
    )

    if "final_observation" in infos:
        assert infos["final_observation"].shape == (args.num_envs, *envs.single_observation_space.shape)
        assert infos["final_observation"].device.type == args.device
        print(f"    -> final_observation present, shape {tuple(infos['final_observation'].shape)}")

horizon = find_max_episode_steps_value(envs._env)
print(f"\nfind_max_episode_steps_value(envs._env) = {horizon}")
assert isinstance(horizon, int) and horizon > 0

print("\nTesting eval_envs (COLLECT_DATA_FOR_POSTPROCESSING=True)...")
eval_obs, eval_info = eval_envs.reset()
print(f"eval reset() -> obs shape {tuple(eval_obs.shape)}")
assert eval_obs.shape[0] == args.num_eval_envs

print("\nAll checks passed.")