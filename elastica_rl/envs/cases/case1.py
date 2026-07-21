"""
Constants ported from Elastica-RL-control/Case1/logging_bio_args.py.

Edits:
  - NU: 30 -> 3.0 (old nu was a mass-dependent force; damping_constant is a
    direct decay rate -- same numeral is not the same physics; see PORTING_NOTES.md)
  - max_rate_of_change_of_activation: inf -> 0.1 (unconstrained + responsive
    rod caused NaN instability; not an issue under the old, effectively-frozen dynamics)
  - COLLECT_DATA_FOR_POSTPROCESSING removed (now a train/eval choice set in vector_env.py)
  - num_obstacles removed (dead param -- base_env.py never reads it)

Case 1 config: 3D tracking of a randomly moving target (CoRL 2020 paper).
Ported from Elastica-RL-control/Case1/logging_bio_args.py — task/physics
constants only, everything algorithm-specific stripped out. registry.py
pairs this with PyElasticaEnv to build the env for env_id="PyElastica-Case1-v0".
"""

import numpy as np

CASE1_ENV_KWARGS = dict(
    final_time=10,
    num_steps_per_update=7,
    number_of_control_points=6,
    alpha=75,
    beta=75,
    target_position=[-0.4, 0.6, 0.2],
    mode=4,                        # randomly moving target
    target_v=0.5,
    boundary=[-0.6, 0.6, 0.3, 0.9, -0.6, 0.6],
    E=1e7,
    sim_dt=2.0e-4,
    n_elem=20,
    NU=3.0,
    dim=3.0,                       # normal + binormal actuation only (no twist)
    max_rate_of_change_of_activation=0.1,
)