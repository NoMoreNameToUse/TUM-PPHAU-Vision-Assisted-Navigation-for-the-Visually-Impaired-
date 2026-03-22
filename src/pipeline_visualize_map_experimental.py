#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

# =====================================================
# SAME SETTINGS AS YOUR SCRIPT  (important)
# =====================================================
PLY_PATH = "data/results/orbslam3-slam-results/map_points.ply"

BASE_ROLL  = -105
BASE_PITCH = 3
BASE_YAW   = 2

BASE_ROT = R.from_euler(
    "xyz",
    [BASE_ROLL, BASE_PITCH, BASE_YAW],
    degrees=True
)

# =====================================================
# loaders (same as yours)
# =====================================================
def load_xyz_ply(path):
    with open(path, "r") as f:
        while "end_header" not in f.readline():
            pass
        return np.loadtxt(f, dtype=np.float32)
    
def load_traj(path):
    data = np.loadtxt(path)
    return data[:, 1:4].astype(np.float32)


TRAJ_PATH = "data/results/orbslam3-slam-results/CameraTrajectory.txt"

traj_raw = load_traj(TRAJ_PATH)
traj = BASE_ROT.apply(traj_raw)   # SAME transform as points


# =====================================================
# STEP 1 — load + transform
# =====================================================
points_raw = load_xyz_ply(PLY_PATH)
points = BASE_ROT.apply(points_raw)   # identical transform


# =====================================================
# STEP 2 — floor filtering (same logic you used)
# =====================================================
Z_THRESH = -0.55
RADIUS = 0.08
MIN_NEIGHBORS = 4

mask = points[:, 2] < Z_THRESH
pts = points[mask]

tree = cKDTree(pts[:, :2])
neighbors = tree.query_ball_point(pts[:, :2], r=RADIUS)
keep_mask = np.array([len(n) >= MIN_NEIGHBORS for n in neighbors])

floor_pts = pts[keep_mask]

print("floor pts:", len(floor_pts))


# =====================================================
# STEP 3 — project to 2D
# =====================================================
xy = floor_pts[:, :2]
# =====================================================
# INTERACTIVE NAV MAP (metric correct version)
# =====================================================
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Slider
from scipy.ndimage import label, binary_dilation


traj_xy = traj[:, :2]

xmin, ymin = xy.min(axis=0)
xmax, ymax = xy.max(axis=0)


# =====================================================
# Build map (resolution only changes discretization)
# =====================================================
def build_nav_map(resolution, robot_radius):

    w = int((xmax - xmin) / resolution) + 1
    h = int((ymax - ymin) / resolution) + 1

    grid = np.zeros((h, w), dtype=np.uint8)

    ix = ((xy[:, 0] - xmin) / resolution).astype(int)
    iy = ((xy[:, 1] - ymin) / resolution).astype(int)

    grid[iy, ix] = 1

    # -------- fast inflation ----------
    infl = max(1, int(robot_radius / resolution))
    structure = np.ones((2 * infl + 1, 2 * infl + 1))
    inflated = binary_dilation(grid, structure)

    nav_map = 1 - inflated

    # keep largest connected free region
    labels, _ = label(nav_map)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    nav_map = (labels == sizes.argmax()).astype(np.uint8)

    return nav_map


# =====================================================
# FIGURE LAYOUT
# =====================================================
init_res = 0.01
init_rad = 0.12

fig = plt.figure(figsize=(8, 9))
gs = gridspec.GridSpec(3, 1, height_ratios=[20, 1, 1])

ax_map = fig.add_subplot(gs[0])
ax_res = fig.add_subplot(gs[1])
ax_rad = fig.add_subplot(gs[2])


nav_map = build_nav_map(init_res, init_rad)

im = ax_map.imshow(
    nav_map,
    origin="lower",
    cmap="gray",
    interpolation="nearest",
    extent=[xmin, xmax, ymin, ymax],  # ⭐ metric coordinates
)

# trajectory plotted directly in meters
traj_line, = ax_map.plot(traj_xy[:, 0], traj_xy[:, 1], 'r-', linewidth=2)
start_dot = ax_map.scatter(traj_xy[0, 0], traj_xy[0, 1], c='lime', s=80)
end_dot = ax_map.scatter(traj_xy[-1, 0], traj_xy[-1, 1], c='blue', s=80)

ax_map.set_title("Navigation map + trajectory")
ax_map.set_aspect("equal")


# =====================================================
# SLIDERS
# =====================================================
slider_res = Slider(ax_res, "Resolution (m)", 0.002, 0.05, valinit=init_res)
slider_rad = Slider(ax_rad, "Robot radius (m)", 0.0, 0.4, valinit=init_rad)


# =====================================================
# UPDATE
# =====================================================
def update(_):

    nav_map = build_nav_map(slider_res.val, slider_rad.val)

    im.set_data(nav_map)

    fig.canvas.draw_idle()


slider_res.on_changed(update)
slider_rad.on_changed(update)

plt.tight_layout()
plt.show()
