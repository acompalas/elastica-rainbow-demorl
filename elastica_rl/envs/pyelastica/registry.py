"""
env_id -> (env_class, env_kwargs) lookup for PyElastica environments.
vector_env.py's make_envs(args, run_name) uses this to build the right
env class with the right task config from args.env_id, without needing
to know about individual cases directly. Add a case (e.g. Case 2) by adding
one entry here — no other file needs to change.
"""

from .base_env import PyElasticaEnv
from ..cases.case1 import CASE1_ENV_KWARGS

PYELASTICA_ENV_REGISTRY = {
    "PyElastica-Case1-v0": (PyElasticaEnv, CASE1_ENV_KWARGS),
}


def get_pyelastica_env_spec(env_id: str):
    """
    Look up the (env_class, env_kwargs) pair for a registered PyElastica
    env_id. Raises a clear error on typos/unregistered ids rather than
    letting a KeyError surface from deep inside vector_env.py.
    """
    if env_id not in PYELASTICA_ENV_REGISTRY:
        raise ValueError(
            f"Unknown PyElastica env_id '{env_id}'. Registered ids: "
            f"{list(PYELASTICA_ENV_REGISTRY.keys())}"
        )
    return PYELASTICA_ENV_REGISTRY[env_id]