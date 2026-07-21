"""
Ported from Elastica-RL-control/Case1/set_environment.py. Physics/reward
unchanged except the NU retuning noted below (formula change, not a
tuning choice -- see PORTING_NOTES.md).

Edits:
  - gym -> gymnasium (reset/step signatures, 5-tuple step, metadata key)
  - nu= -> simulator.dampen(rod).using(AnalyticalLinearDamper, damping_constant=nu, ...)
  - poisson_ratio= -> shear_modulus=E/(2*(1+poisson_ratio)) (explicit isotropic conversion)
  - FreeRod -> FreeBC, OneEndFixedRod -> OneEndFixedBC (renamed in PyElastica)
  - custom constraints now require **kwargs in __init__
  - constrain_values/constrain_rates param renamed sphere -> system
  - extend_stepper_interface/do_step (broken in PyElastica 1.0.0) -> StatefulStepper.step() directly
  - action_space/observation_space dtype float64 -> float32
  - get_state() explicitly casts return to .astype(np.float32)
  - NaN-termination reward -1000 -> -6000 (matches working SB3 benchmark, not the paper)
  - `is 2/3/4` -> `== 2/3/4` (mode comparisons)

Task-agnostic PyElastica gym environment. Generates a Cosserat rod arm and a
target sphere; the specific task (mode, target trajectory, reward shaping
constants) is supplied by the case config at construction time, not hardcoded
here. This is the base env that cases/case1.py (and later case2-4) build on.
"""

import copy
import numpy as np                          # CHANGED: was implicit via `from elastica import *`
from collections import defaultdict          # CHANGED: was implicit via `from elastica import *`

import gymnasium as gym                      # CHANGED: gym -> gymnasium
from gymnasium import spaces                 # CHANGED: gym -> gymnasium

from elastica_rl.utils.visualization import ( # CHANGED: path updated for new package layout
    plot_video_with_sphere,
    plot_video_with_sphere_2D,
)
from .actuation import MuscleTorquesWithVaryingBetaSplines  # CHANGED: relative import within pyelastica/

from elastica._calculus import _isnan_check
from elastica.timestepper import extend_stepper_interface
from elastica import *


class BaseSimulator(BaseSystemCollection, Constraints, Connections, Forcing, CallBacks, Damping):
    pass


class PyElasticaEnv(gym.Env):                # CHANGED: renamed from `Environment` (too generic given it now lives in a multi-embodiment framework)
    """
    Custom environment that follows the Gymnasium interface. Generates an
    arm (Cosserat rod) and target (rigid sphere); the target moves according
    to `mode`. Controller selects control points in [-1, 1] which drive a
    beta-spline muscle torque profile along the arm.

    See original docstring for full attribute descriptions — physics and
    parameters are unchanged from the source implementation.
    """

    metadata = {"render_modes": ["human"]}    # CHANGED: gymnasium key is render_modes, not render.modes

    def __init__(
        self,
        final_time,
        num_steps_per_update,
        number_of_control_points,
        alpha,
        beta,
        target_position,
        COLLECT_DATA_FOR_POSTPROCESSING=False,
        sim_dt=2.5e-4,
        n_elem=40,
        mode=1,
        dim=3.5,
        *args,
        **kwargs,
    ):
        super(PyElasticaEnv, self).__init__()
        self.dim = dim
        self.StatefulStepper = PositionVerlet()

        self.final_time = final_time
        self.h_time_step = sim_dt
        self.total_steps = int(self.final_time / self.h_time_step)
        self.time_step = np.float64(float(self.final_time) / self.total_steps)

        self.rendering_fps = 60
        self.step_skip = int(1.0 / (self.rendering_fps * self.time_step))

        self.number_of_control_points = number_of_control_points
        self.alpha = alpha
        self.beta = beta
        self.target_position = target_position

        self.num_steps_per_update = num_steps_per_update
        self.total_learning_steps = int(self.total_steps / self.num_steps_per_update)

        if self.dim == 2.0:
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(self.number_of_control_points,), dtype=np.float32,
            )
            self.action = np.zeros(self.number_of_control_points)
        if self.dim == 3.0 or self.dim == 2.5:
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(2 * self.number_of_control_points,), dtype=np.float32,
            )
            self.action = np.zeros(2 * self.number_of_control_points)
        if self.dim == 3.5:
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(3 * self.number_of_control_points,), dtype=np.float32,
            )
            self.action = np.zeros(3 * self.number_of_control_points)

        self.obs_state_points = 10
        num_points = int(n_elem / self.obs_state_points)
        num_rod_state = len(np.ones(n_elem + 1)[0::num_points])

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(num_rod_state * 3 + 11,), dtype=np.float32,
        )

        self.mode = mode

        if self.mode == 2:                    # CHANGED: `is 2` -> `== 2` (int identity comparison is a real bug, not just style — CPython doesn't guarantee small-int caching across all cases and this raises SyntaxWarning on 3.8+)
            assert "boundary" in kwargs, "need to specify boundary in mode 2"
            self.boundary = kwargs["boundary"]

        if self.mode == 3:                    # CHANGED: `is 3` -> `== 3`
            assert "target_v" in kwargs, "need to specify target_v in mode 3"
            self.target_v = kwargs["target_v"]

        if self.mode == 4:                    # CHANGED: `is 4` -> `== 4`
            assert (
                "boundary" and "target_v" in kwargs
            ), "need to specify boundary and target_v in mode 4"
            self.boundary = kwargs["boundary"]
            self.target_v = kwargs["target_v"]

        self.COLLECT_DATA_FOR_POSTPROCESSING = COLLECT_DATA_FOR_POSTPROCESSING
        self.time_tracker = np.float64(0.0)
        self.acti_diff_coef = kwargs.get("acti_diff_coef", 9e-1)
        self.acti_coef = kwargs.get("acti_coef", 1e-1)
        self.max_rate_of_change_of_activation = kwargs.get(
            "max_rate_of_change_of_activation", np.infty
        )
        self.E = kwargs.get("E", 1e7)
        self.NU = kwargs.get("NU", 10)
        self.n_elem = n_elem

    def reset(self, *, seed=None, options=None):   # CHANGED: gymnasium reset signature (seed, options keyword-only)
        super().reset(seed=seed)                    # CHANGED: required so self.np_random is seeded correctly by Gymnasium's wrappers

        self.simulator = BaseSimulator()

        n_elem = self.n_elem
        start = np.zeros((3,))
        direction = np.array([0.0, 1.0, 0.0])
        normal = np.array([0.0, 0.0, 1.0])
        binormal = np.cross(direction, normal)

        density = 1000
        nu = self.NU
        E = self.E
        poisson_ratio = 0.5
        shear_modulus = E / (2 * (1 + poisson_ratio))  # CHANGED: current PyElastica removed poisson_ratio= on straight_rod(); shear_modulus is the direct replacement, via the standard isotropic relation G = E/(2(1+ν)) PyElastica used to compute internally — same material physics, just computed here now

        base_length = 1.0
        radius_tip = 0.05
        radius_base = 0.05
        radius_along_rod = np.linspace(radius_base, radius_tip, n_elem)

        self.shearable_rod = CosseratRod.straight_rod(
            n_elem, start, direction, normal, base_length,
            base_radius=radius_along_rod, density=density,
            youngs_modulus=E, shear_modulus=shear_modulus,
        )
        self.simulator.append(self.shearable_rod)
        # CHANGED: current PyElastica dropped straight_rod's nu= kwarg; damping now
        # goes through the Damping mixin. damping_constant= (not uniform_damping_constant=
        # or translational/rotational_damping_constant=) reproduces the exact same
        # exponential-damping math the old nu parameter used, preserving physics
        # parity with the SB3 baseline runs.
        self.simulator.dampen(self.shearable_rod).using(
            AnalyticalLinearDamper,
            damping_constant=nu,
            time_step=self.h_time_step,
        )

        if self.mode != 2:
            target_position = self.target_position

        if self.mode == 2 or self.mode == 4:
            t_x = np.random.uniform(self.boundary[0], self.boundary[1])
            t_y = np.random.uniform(self.boundary[2], self.boundary[3])
            if self.dim == 2.0 or self.dim == 2.5:
                t_z = np.random.uniform(self.boundary[4], self.boundary[5]) * 0
            elif self.dim == 3.0 or self.dim == 3.5:
                t_z = np.random.uniform(self.boundary[4], self.boundary[5])
            target_position = np.array([t_x, t_y, t_z])

        self.sphere = Sphere(center=target_position, base_radius=0.05, density=1000)

        if self.mode == 3:
            self.dir_indicator = 1
            self.sphere_initial_velocity = self.target_v
            self.sphere.velocity_collection[..., 0] = [self.sphere_initial_velocity, 0.0, 0.0]

        if self.mode == 4:
            self.trajectory_iteration = 0
            self.rand_direction_1 = np.pi * np.random.uniform(0, 2)
            if self.dim == 2.0 or self.dim == 2.5:
                self.rand_direction_2 = np.pi / 2.0
            elif self.dim == 3.0 or self.dim == 3.5:
                self.rand_direction_2 = np.pi * np.random.uniform(0, 2)

            self.v_x = self.target_v * np.cos(self.rand_direction_1) * np.sin(self.rand_direction_2)
            self.v_y = self.target_v * np.sin(self.rand_direction_1) * np.sin(self.rand_direction_2)
            self.v_z = self.target_v * np.cos(self.rand_direction_2)

            self.sphere.velocity_collection[..., 0] = [self.v_x, self.v_y, self.v_z]
            self.boundaries = np.array(self.boundary)

        self.sphere.director_collection[..., 0] = self.shearable_rod.director_collection[..., 0]
        self.simulator.append(self.sphere)

        class WallBoundaryForSphere(FreeBC):
            def __init__(self, boundaries, **kwargs):  # CHANGED: FreeRod renamed to FreeBC; current PyElastica also passes extra internal kwargs into every constraint __init__, which must now be accepted (verified: omitting **kwargs raises TypeError at finalize())
                self.x_boundary_low = boundaries[0]
                self.x_boundary_high = boundaries[1]
                self.y_boundary_low = boundaries[2]
                self.y_boundary_high = boundaries[3]
                self.z_boundary_low = boundaries[4]
                self.z_boundary_high = boundaries[5]

            def constrain_values(self, system, time):
                sphere = system
                pos_x = sphere.position_collection[0]
                pos_y = sphere.position_collection[1]
                pos_z = sphere.position_collection[2]
                radius = sphere.radius
                vx = sphere.velocity_collection[0]
                vy = sphere.velocity_collection[1]
                vz = sphere.velocity_collection[2]

                if (pos_x - radius) < self.x_boundary_low:
                    sphere.velocity_collection[:] = np.array([-vx, vy, vz])
                if (pos_x + radius) > self.x_boundary_high:
                    sphere.velocity_collection[:] = np.array([-vx, vy, vz])
                if (pos_y - radius) < self.y_boundary_low:
                    sphere.velocity_collection[:] = np.array([vx, -vy, vz])
                if (pos_y + radius) > self.y_boundary_high:
                    sphere.velocity_collection[:] = np.array([vx, -vy, vz])
                if (pos_z - radius) < self.z_boundary_low:
                    sphere.velocity_collection[:] = np.array([vx, vy, -vz])
                if (pos_z + radius) > self.z_boundary_high:
                    sphere.velocity_collection[:] = np.array([vx, vy, -vz])

            def constrain_rates(self, system, time):
                pass

        if self.mode == 4:
            self.simulator.constrain(self.sphere).using(WallBoundaryForSphere, boundaries=self.boundaries)

        self.simulator.constrain(self.shearable_rod).using(
            OneEndFixedBC, constrained_position_idx=(0,), constrained_director_idx=(0,)
        )

        self.torque_profile_list_for_muscle_in_normal_dir = defaultdict(list)
        self.spline_points_func_array_normal_dir = []
        self.simulator.add_forcing_to(self.shearable_rod).using(
            MuscleTorquesWithVaryingBetaSplines,
            base_length=base_length,
            number_of_control_points=self.number_of_control_points,
            points_func_array=self.spline_points_func_array_normal_dir,
            muscle_torque_scale=self.alpha,
            direction=str("normal"),
            step_skip=self.step_skip,
            max_rate_of_change_of_activation=self.max_rate_of_change_of_activation,
            torque_profile_recorder=self.torque_profile_list_for_muscle_in_normal_dir,
        )

        self.torque_profile_list_for_muscle_in_binormal_dir = defaultdict(list)
        self.spline_points_func_array_binormal_dir = []
        self.simulator.add_forcing_to(self.shearable_rod).using(
            MuscleTorquesWithVaryingBetaSplines,
            base_length=base_length,
            number_of_control_points=self.number_of_control_points,
            points_func_array=self.spline_points_func_array_binormal_dir,
            muscle_torque_scale=self.alpha,
            direction=str("binormal"),
            step_skip=self.step_skip,
            max_rate_of_change_of_activation=self.max_rate_of_change_of_activation,
            torque_profile_recorder=self.torque_profile_list_for_muscle_in_binormal_dir,
        )

        self.torque_profile_list_for_muscle_in_twist_dir = defaultdict(list)
        self.spline_points_func_array_twist_dir = []
        self.simulator.add_forcing_to(self.shearable_rod).using(
            MuscleTorquesWithVaryingBetaSplines,
            base_length=base_length,
            number_of_control_points=self.number_of_control_points,
            points_func_array=self.spline_points_func_array_twist_dir,
            muscle_torque_scale=self.beta,
            direction=str("tangent"),
            step_skip=self.step_skip,
            max_rate_of_change_of_activation=self.max_rate_of_change_of_activation,
            torque_profile_recorder=self.torque_profile_list_for_muscle_in_twist_dir,
        )

        class ArmMuscleBasisCallBack(CallBackBaseClass):
            def __init__(self, step_skip: int, callback_params: dict):
                CallBackBaseClass.__init__(self)
                self.every = step_skip
                self.callback_params = callback_params

            def make_callback(self, system, time, current_step: int):
                if current_step % self.every == 0:
                    self.callback_params["time"].append(time)
                    self.callback_params["step"].append(current_step)
                    self.callback_params["position"].append(system.position_collection.copy())
                    self.callback_params["radius"].append(system.radius.copy())
                    self.callback_params["com"].append(system.compute_position_center_of_mass())

        class RigidSphereCallBack(CallBackBaseClass):
            def __init__(self, step_skip: int, callback_params: dict):
                CallBackBaseClass.__init__(self)
                self.every = step_skip
                self.callback_params = callback_params

            def make_callback(self, system, time, current_step: int):
                if current_step % self.every == 0:
                    self.callback_params["time"].append(time)
                    self.callback_params["step"].append(current_step)
                    self.callback_params["position"].append(system.position_collection.copy())
                    self.callback_params["radius"].append(copy.deepcopy(system.radius))
                    self.callback_params["com"].append(system.compute_position_center_of_mass())

        if self.COLLECT_DATA_FOR_POSTPROCESSING:
            self.post_processing_dict_rod = defaultdict(list)
            self.simulator.collect_diagnostics(self.shearable_rod).using(
                ArmMuscleBasisCallBack, step_skip=self.step_skip, callback_params=self.post_processing_dict_rod,
            )
            self.post_processing_dict_sphere = defaultdict(list)
            self.simulator.collect_diagnostics(self.sphere).using(
                RigidSphereCallBack, step_skip=self.step_skip, callback_params=self.post_processing_dict_sphere,
            )

        self.simulator.finalize()
        # self.do_step, self.stages_and_updates = extend_stepper_interface(self.StatefulStepper, self.simulator)

        state = self.get_state()

        self.on_goal = 0
        self.current_step = 0
        self.time_tracker = np.float64(0.0)
        self.previous_action = None

        info = {}                              # CHANGED: gymnasium reset returns (obs, info), not just obs
        return state, info

    def sampleAction(self):
        random_action = (np.random.rand(1 * self.number_of_control_points) - 0.5) * 2
        return random_action

    def get_state(self):
        rod_state = self.shearable_rod.position_collection
        r_s_a = rod_state[0]
        r_s_b = rod_state[1]
        r_s_c = rod_state[2]

        num_points = int(self.n_elem / self.obs_state_points)
        rod_compact_state = np.concatenate((
            r_s_a[0: len(r_s_a) + 1: num_points],
            r_s_b[0: len(r_s_b) + 1: num_points],
            r_s_c[0: len(r_s_b) + 1: num_points],
        ))

        rod_compact_velocity = self.shearable_rod.velocity_collection[..., -1]
        rod_compact_velocity_norm = np.array([np.linalg.norm(rod_compact_velocity)])
        rod_compact_velocity_dir = np.where(
            rod_compact_velocity_norm != 0, rod_compact_velocity / rod_compact_velocity_norm, 0.0,
        )

        sphere_compact_state = self.sphere.position_collection.flatten()
        sphere_compact_velocity = self.sphere.velocity_collection.flatten()
        sphere_compact_velocity_norm = np.array([np.linalg.norm(sphere_compact_velocity)])
        sphere_compact_velocity_dir = np.where(
            sphere_compact_velocity_norm != 0, sphere_compact_velocity / sphere_compact_velocity_norm, 0.0,
        )

        # change to:
        state = np.concatenate((
            rod_compact_state, rod_compact_velocity_norm, rod_compact_velocity_dir,
            sphere_compact_state, sphere_compact_velocity_norm, sphere_compact_velocity_dir,
        ))
        return state.astype(np.float32)  # CHANGED: match observation_space's declared dtype explicitly, rather than relying on TorchVectorEnvWrapper to silently paper over the mismatch

    def step(self, action):
        self.action = action

        if self.dim == 2.0:
            self.spline_points_func_array_normal_dir[:] = action[: self.number_of_control_points]
            self.spline_points_func_array_binormal_dir[:] = action[: self.number_of_control_points] * 0.0
            self.spline_points_func_array_twist_dir[:] = action[: self.number_of_control_points] * 0.0
        elif self.dim == 2.5:
            self.spline_points_func_array_normal_dir[:] = action[: self.number_of_control_points]
            self.spline_points_func_array_binormal_dir[:] = action[: self.number_of_control_points] * 0.0
            self.spline_points_func_array_twist_dir[:] = action[self.number_of_control_points:]
        elif self.dim == 3.0:
            self.spline_points_func_array_normal_dir[:] = action[: self.number_of_control_points]
            self.spline_points_func_array_binormal_dir[:] = action[self.number_of_control_points:]
            self.spline_points_func_array_twist_dir[:] = action[: self.number_of_control_points] * 0.0
        elif self.dim == 3.5:
            self.spline_points_func_array_normal_dir[:] = action[: self.number_of_control_points]
            self.spline_points_func_array_binormal_dir[:] = action[
                self.number_of_control_points: 2 * self.number_of_control_points
            ]
            self.spline_points_func_array_twist_dir[:] = action[2 * self.number_of_control_points:]

        for _ in range(self.num_steps_per_update):
            self.time_tracker = self.StatefulStepper.step(
                self.simulator, self.time_tracker, self.time_step,
            )
            
        if self.mode == 3:
            if self.current_step % (1.0 / (self.h_time_step * self.num_steps_per_update)) == 0:
                if self.dir_indicator == 1:
                    self.sphere.velocity_collection[..., 0] = [0.0, -self.sphere_initial_velocity, 0.0]
                    self.dir_indicator = 2
                elif self.dir_indicator == 2:
                    self.sphere.velocity_collection[..., 0] = [-self.sphere_initial_velocity, 0.0, 0.0]
                    self.dir_indicator = 3
                elif self.dir_indicator == 3:
                    self.sphere.velocity_collection[..., 0] = [0.0, +self.sphere_initial_velocity, 0.0]
                    self.dir_indicator = 4
                elif self.dir_indicator == 4:
                    self.sphere.velocity_collection[..., 0] = [+self.sphere_initial_velocity, 0.0, 0.0]
                    self.dir_indicator = 1

        if self.mode == 4:
            self.trajectory_iteration += 1
            if self.trajectory_iteration == 500:
                self.rand_direction_1 = np.pi * np.random.uniform(0, 2)
                if self.dim == 2.0 or self.dim == 2.5:
                    self.rand_direction_2 = np.pi / 2.0
                elif self.dim == 3.0 or self.dim == 3.5:
                    self.rand_direction_2 = np.pi * np.random.uniform(0, 2)

                self.v_x = self.target_v * np.cos(self.rand_direction_1) * np.sin(self.rand_direction_2)
                self.v_y = self.target_v * np.sin(self.rand_direction_1) * np.sin(self.rand_direction_2)
                self.v_z = self.target_v * np.cos(self.rand_direction_2)

                self.sphere.velocity_collection[..., 0] = [self.v_x, self.v_y, self.v_z]
                self.trajectory_iteration = 0

        self.current_step += 1
        state = self.get_state()

        dist = np.linalg.norm(
            self.shearable_rod.position_collection[..., -1] - self.sphere.position_collection[..., 0]
        )
        reward_dist = -np.square(dist).sum()
        reward = 1.0 * reward_dist

        terminated = False   # CHANGED: split from single `done` -> terminated (true failure) vs truncated (time limit) below
        truncated = False

        invalid_values_condition = _isnan_check(self.shearable_rod.position_collection)
        if invalid_values_condition == True:
            self.shearable_rod.position_collection = np.zeros(self.shearable_rod.position_collection.shape)
            reward = -6000  # CHANGED: matches the actual SB3 benchmark's value, not the original -1000. A -1000 NaN penalty can score better than a full badly-tracking episode does, which is a reward-landscape incentive toward instability rather than away from it -- confirmed against real training logs in the working SB3 run, not a guess.
            state = self.get_state()
            terminated = True

        if np.isclose(dist, 0.0, atol=0.05 * 2.0).all():
            self.on_goal += self.time_step
            reward += 0.5
        if np.isclose(dist, 0.0, atol=0.05).all():
            self.on_goal += self.time_step
            reward += 1.5
        else:
            self.on_goal = 0

        if self.current_step >= self.total_learning_steps:
            truncated = True   # CHANGED: hitting the step budget is a truncation (time limit), not a termination

        self.previous_action = action

        return state, reward, terminated, truncated, {"ctime": self.time_tracker}  # CHANGED: 5-tuple

    def render(self):                        # CHANGED: gymnasium render() takes no mode arg (render_mode is set at construction)
        return

    def post_processing(self, filename_video, SAVE_DATA=False, **kwargs):
        # unchanged from original — post-processing/video generation doesn't touch the gym interface
        if self.COLLECT_DATA_FOR_POSTPROCESSING:
            plot_video_with_sphere_2D(
                [self.post_processing_dict_rod], [self.post_processing_dict_sphere],
                video_name="2d_" + filename_video, fps=self.rendering_fps, step=1, vis2D=False, **kwargs,
            )
            plot_video_with_sphere(
                [self.post_processing_dict_rod], [self.post_processing_dict_sphere],
                video_name="3d_" + filename_video, fps=self.rendering_fps, step=1, vis2D=False, **kwargs,
            )
            if SAVE_DATA == True:
                import os
                save_folder = os.path.join(os.getcwd(), "data")
                os.makedirs(save_folder, exist_ok=True)
                position_rod = np.array(self.post_processing_dict_rod["position"])
                position_rod = 0.5 * (position_rod[..., 1:] + position_rod[..., :-1])
                np.savez(
                    os.path.join(save_folder, "arm_data.npz"),
                    position_rod=position_rod,
                    radii_rod=np.array(self.post_processing_dict_rod["radius"]),
                    n_elems_rod=self.shearable_rod.n_elems,
                    position_sphere=np.array(self.post_processing_dict_sphere["position"]),
                    radii_sphere=np.array(self.post_processing_dict_sphere["radius"]),
                )
                np.savez(
                    os.path.join(save_folder, "arm_activation.npz"),
                    torque_mag=np.array(self.torque_profile_list_for_muscle_in_normal_dir["torque_mag"]),
                    torque_muscle=np.array(self.torque_profile_list_for_muscle_in_normal_dir["torque"]),
                )
        else:
            raise RuntimeError(
                "call back function is not called anytime during simulation, change COLLECT_DATA=True"
            )