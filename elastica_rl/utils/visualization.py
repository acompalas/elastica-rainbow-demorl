"""
Ported from Elastica-RL-control/Case1/post_processing.py. Rendering logic
unchanged.

Edits:
  - cm.get_cmap(name, n) -> matplotlib.colormaps[name].resampled(n) (deprecated API)
  - "seaborn-whitegrid" -> "seaborn-v0_8-whitegrid" (style renamed in matplotlib 3.6+)

Post-processing / matplotlib preview rendering for PyElastica rollouts.
Ported from Elastica-RL-control/Case1/post_processing.py — imported by
base_env.py's post_processing() method for the quick 2D/3D preview videos.
The high-quality POV-Ray render is a separate, non-Python pipeline (see
elastica_rl/visualization/case1/rendering/).
"""

import numpy as np
import matplotlib
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib import cm
from tqdm import tqdm

from typing import Dict, Sequence


def plot_video_with_sphere(
    rods_history: Sequence[Dict],
    sphere_history: Sequence[Dict],
    video_name="video.mp4",
    fps=60,
    step=1,
    vis2D=True,
    **kwargs,
):
    plt.rcParams.update({"font.size": 22})

    import matplotlib.animation as animation
    from matplotlib.patches import Circle
    from mpl_toolkits.mplot3d import proj3d, Axes3D

    sim_time = np.array(sphere_history[0]["time"])

    n_visualized_spheres = len(sphere_history)
    sphere_radii = [x["radius"] for x in sphere_history]
    sphere_history_unpacker = lambda sph_idx, t_idx: (
        sphere_history[sph_idx]["position"][t_idx],
        sphere_history[sph_idx]["radius"][t_idx],
    )
    sphere_cmap = matplotlib.colormaps["Spectral"].resampled(n_visualized_spheres)  # CHANGED: cm.get_cmap(name, n) -> colormaps[name].resampled(n), deprecated API

    n_visualized_rods = len(rods_history)
    rod_history_unpacker = lambda rod_idx, t_idx: (
        rods_history[rod_idx]["position"][t_idx],
        rods_history[rod_idx]["radius"][t_idx],
    )
    com_history_unpacker = lambda rod_idx, t_idx: rods_history[rod_idx]["com"][time_idx]

    print("plot scene visualization video")
    FFMpegWriter = animation.writers["ffmpeg"]
    metadata = dict(title="Movie Test", artist="Matplotlib", comment="Movie support!")
    writer = FFMpegWriter(fps=fps, metadata=metadata)
    dpi = kwargs.get("dpi", 100)

    xlim = kwargs.get("x_limits", (-1.0, 1.0))
    ylim = kwargs.get("y_limits", (-1.0, 1.0))
    zlim = kwargs.get("z_limits", (-0.0, 1.0))

    difference = lambda x: x[1] - x[0]
    max_axis_length = max(difference(xlim), difference(ylim))
    scaling_factor = (2 * 0.1) / max_axis_length
    scaling_factor *= 2.6e3

    fig = plt.figure(2, figsize=(10, 8), frameon=True, dpi=dpi)
    ax = plt.axes(projection="3d")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)

    time_idx = 0
    rod_scatters = [None for _ in range(n_visualized_rods)]

    for rod_idx in range(n_visualized_rods):
        inst_position, inst_radius = rod_history_unpacker(rod_idx, time_idx)
        inst_position = 0.5 * (inst_position[..., 1:] + inst_position[..., :-1])
        inst_com = com_history_unpacker(rod_idx, time_idx)

        rod_scatters[rod_idx] = ax.scatter(
            inst_position[2], inst_position[0], inst_position[1],
            s=np.pi * (scaling_factor * inst_radius) ** 2,
        )

    sphere_artists = [None for _ in range(n_visualized_spheres)]
    for sphere_idx in range(n_visualized_spheres):
        sphere_position, sphere_radius = sphere_history_unpacker(sphere_idx, time_idx)
        sphere_artists[sphere_idx] = ax.scatter(
            sphere_position[2], sphere_position[0], sphere_position[1],
            s=np.pi * (scaling_factor * inst_radius) ** 2,
        )
        ax.add_artist(sphere_artists[sphere_idx])

    video_name = "2D_" + video_name

    with writer.saving(fig, video_name, dpi):
        with plt.style.context("seaborn-v0_8-whitegrid"):  # CHANGED: "seaborn-whitegrid" was renamed in matplotlib 3.6+; old name raises OSError
            for time_idx in tqdm(range(0, sim_time.shape[0], int(step))):
                for rod_idx in range(n_visualized_rods):
                    inst_position, inst_radius = rod_history_unpacker(rod_idx, time_idx)
                    inst_position = 0.5 * (inst_position[..., 1:] + inst_position[..., :-1])

                    rod_scatters[rod_idx]._offsets3d = (
                        inst_position[2], inst_position[0], inst_position[1],
                    )
                    rod_scatters[rod_idx].set_sizes(
                        np.pi * (scaling_factor * inst_radius) ** 2 * 0.1
                    )

                for sphere_idx in range(n_visualized_spheres):
                    sphere_position, _ = sphere_history_unpacker(sphere_idx, time_idx)
                    sphere_artists[sphere_idx]._offsets3d = (
                        sphere_position[2], sphere_position[0], sphere_position[1],
                    )

                writer.grab_frame()

    plt.close(plt.gcf())


def plot_video_with_sphere_2D(
    rods_history: Sequence[Dict],
    sphere_history: Sequence[Dict],
    video_name="video_2D.mp4",
    fps=60,
    step=1,
    vis2D=True,
    **kwargs,
):
    plt.rcParams.update({"font.size": 22})

    import matplotlib.animation as animation
    from matplotlib.patches import Circle

    sim_time = np.array(sphere_history[0]["time"])

    n_visualized_spheres = len(sphere_history)
    sphere_radii = [x["radius"] for x in sphere_history]
    sphere_history_unpacker = lambda sph_idx, t_idx: (
        sphere_history[sph_idx]["position"][t_idx],
        sphere_history[sph_idx]["radius"][t_idx],
    )
    sphere_cmap = matplotlib.colormaps["Spectral"].resampled(n_visualized_spheres)  # CHANGED: same deprecated-API fix as above

    n_visualized_rods = len(rods_history)
    rod_history_unpacker = lambda rod_idx, t_idx: (
        rods_history[rod_idx]["position"][t_idx],
        rods_history[rod_idx]["radius"][t_idx],
    )
    com_history_unpacker = lambda rod_idx, t_idx: rods_history[rod_idx]["com"][time_idx]

    print("plot scene visualization video")
    FFMpegWriter = animation.writers["ffmpeg"]
    metadata = dict(title="Movie Test", artist="Matplotlib", comment="Movie support!")
    writer = FFMpegWriter(fps=fps, metadata=metadata)
    dpi = kwargs.get("dpi", 100)

    xlim = kwargs.get("x_limits", (-1.0, 1.0))
    ylim = kwargs.get("y_limits", (-1.0, 1.0))
    zlim = kwargs.get("z_limits", (-0.05, 1.0))

    difference = lambda x: x[1] - x[0]
    max_axis_length = max(difference(xlim), difference(ylim))
    scaling_factor = (2 * 0.1) / max_axis_length
    scaling_factor *= 2.6e3

    fig = plt.figure(2, figsize=(10, 8), frameon=True, dpi=dpi)
    ax = fig.add_subplot(111)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    time_idx = 0
    rod_lines = [None for _ in range(n_visualized_rods)]
    rod_com_lines = [None for _ in range(n_visualized_rods)]
    rod_scatters = [None for _ in range(n_visualized_rods)]

    for rod_idx in range(n_visualized_rods):
        inst_position, inst_radius = rod_history_unpacker(rod_idx, time_idx)
        inst_position = 0.5 * (inst_position[..., 1:] + inst_position[..., :-1])
        rod_lines[rod_idx] = ax.plot(inst_position[0], inst_position[1], "r", lw=0.5)[0]
        inst_com = com_history_unpacker(rod_idx, time_idx)
        rod_com_lines[rod_idx] = ax.plot(inst_com[0], inst_com[1], "k--", lw=2.0)[0]

        rod_scatters[rod_idx] = ax.scatter(
            inst_position[0], inst_position[1],
            s=np.pi * (scaling_factor * inst_radius) ** 2,
        )

    sphere_artists = [None for _ in range(n_visualized_spheres)]
    for sphere_idx in range(n_visualized_spheres):
        sphere_position, sphere_radius = sphere_history_unpacker(sphere_idx, time_idx)
        sphere_artists[sphere_idx] = Circle(
            (sphere_position[0], sphere_position[1]),
            sphere_radius,
            color=sphere_cmap(sphere_idx),
        )
        ax.add_artist(sphere_artists[sphere_idx])

    ax.set_aspect("equal")
    video_name = "2D_" + video_name

    with writer.saving(fig, video_name, dpi):
        with plt.style.context("seaborn-v0_8-whitegrid"):  # CHANGED: same style-name fix as above
            for time_idx in tqdm(range(0, sim_time.shape[0], int(step))):
                for rod_idx in range(n_visualized_rods):
                    inst_position, inst_radius = rod_history_unpacker(rod_idx, time_idx)
                    inst_position = 0.5 * (inst_position[..., 1:] + inst_position[..., :-1])

                    rod_lines[rod_idx].set_xdata(inst_position[0])
                    rod_lines[rod_idx].set_ydata(inst_position[1])

                    com = com_history_unpacker(rod_idx, time_idx)
                    rod_com_lines[rod_idx].set_xdata(com[0])
                    rod_com_lines[rod_idx].set_ydata(com[1])

                    rod_scatters[rod_idx].set_offsets(inst_position[:2].T)
                    rod_scatters[rod_idx].set_sizes(np.pi * (scaling_factor * inst_radius) ** 2)

                for sphere_idx in range(n_visualized_spheres):
                    sphere_position, _ = sphere_history_unpacker(sphere_idx, time_idx)
                    sphere_artists[sphere_idx].center = (sphere_position[0], sphere_position[1])

                writer.grab_frame()