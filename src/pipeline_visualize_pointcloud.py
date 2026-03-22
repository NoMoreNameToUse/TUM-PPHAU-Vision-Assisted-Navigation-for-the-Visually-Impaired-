import numpy as np
import viser
import imageio.v2 as imageio
from scipy.spatial.transform import Rotation as R
import time

FPS = 20

### Change Me! 
PLY_PATH = "data/results/orbslam3-slam-results/map_points.ply"
TRAJ_PATH = "data/results/orbslam3-slam-results/CameraTrajectory.txt"
## TODO: Put this into config
IMG_DIR = "data/raw/final-recording-dataset-run2-2/rgb"

# -------------------------------------------------
# ⭐ BASE ALIGNMENT
# -------------------------------------------------
BASE_ROLL  = -105
BASE_PITCH = 3
BASE_YAW   = 2
# -------------------------------------------------

active_client = None
playing = False


# =========================
# loaders
# =========================

def load_xyz_ply(path):
    with open(path, "r") as f:
        while "end_header" not in f.readline():
            pass
        return np.loadtxt(f, dtype=np.float32)


def load_traj(path):
    data = np.loadtxt(path)
    pos = data[:, 1:4].astype(np.float32)
    quat = data[:, 4:8].astype(np.float32)
    return pos, quat


points_raw = load_xyz_ply(PLY_PATH)
traj_raw, quats_raw = load_traj(TRAJ_PATH)


# =========================
# viser server
# =========================

server = viser.ViserServer()


@server.on_client_connect
def _(client):
    global active_client
    active_client = client


# =========================
# BASE ROTATION (data only)
# =========================

BASE_ROT = R.from_euler("xyz", [BASE_ROLL, BASE_PITCH, BASE_YAW], degrees=True)

points = BASE_ROT.apply(points_raw)
traj   = BASE_ROT.apply(traj_raw)
quats  = (BASE_ROT * R.from_quat(quats_raw)).as_quat()


# =========================
# SCENE OBJECTS
# =========================

map_handle = server.scene.add_point_cloud(
    "map",
    points,
    colors=np.full((len(points), 3), 0.15),
    point_size=0.005,
)

trail = server.scene.add_line_segments(
    "trajectory",
    points=np.zeros((1, 2, 3), dtype=np.float32),
    colors=(255, 0, 0),
    line_width=2,
)

cam_frustum = server.scene.add_camera_frustum(
    "camera_frustum",
    fov=60.0,
    aspect=640/480,
    scale=0.072,
    color=(0, 150, 255),
)

world_frame = server.scene.add_frame(
    "world_origin",
    axes_length=0.2,
)

# =========================
# GROUND GRID (fixed bounds)
# =========================

grid_step = 0.5

xmin, xmax = -4.0, 3.0
ymin, ymax = -1.0, 6.0


def make_grid(z):
    xs = np.arange(xmin, xmax + grid_step, grid_step)
    ys = np.arange(ymin, ymax + grid_step, grid_step)

    segs = []

    # vertical lines
    for x in xs:
        segs.append([[x, ymin, z], [x, ymax, z]])

    # horizontal lines
    for y in ys:
        segs.append([[xmin, y, z], [xmax, y, z]])

    return np.array(segs, dtype=np.float32)


ground_handle = server.scene.add_line_segments(
    "ground_grid",
    points=make_grid(-1.6),
    colors=(160, 160, 160),
    line_width=1.0,
)

# =========================
# GUI
# =========================

with server.gui.add_folder("Playback"):
    slider = server.gui.add_slider("frame", 0, len(traj)-1, step=1, initial_value=0)
    play_btn = server.gui.add_button("▶ Play / Pause")
    img_panel = server.gui.add_image(np.zeros((480, 640, 3), dtype=np.uint8))


with server.gui.add_folder("Fine Alignment (deg)"):
    roll_slider  = server.gui.add_slider("Roll",  -10, 10, 0.1, 0)
    pitch_slider = server.gui.add_slider("Pitch", -10, 10, 0.1, 0)
    yaw_slider   = server.gui.add_slider("Yaw",   -10, 10, 0.1, 0)
    reset_btn = server.gui.add_button("Reset fine tune")


with server.gui.add_folder("Ground"):
    ground_slider = server.gui.add_slider("Plane Z", 0.0, 2.0, 0.05, 1.6)



# =========================
# FINE ALIGNMENT (axes only)
# =========================

def update_world_axes():
    fine_rot = R.from_euler(
        "XYZ",
        [roll_slider.value, pitch_slider.value, yaw_slider.value],
        degrees=True,
    )
    qx, qy, qz, qw = fine_rot.as_quat()
    world_frame.wxyz = (qw, qx, qy, qz)


@roll_slider.on_update
@pitch_slider.on_update
@yaw_slider.on_update
def _(_):
    update_world_axes()


@reset_btn.on_click
def _(_):
    roll_slider.value = 0
    pitch_slider.value = 0
    yaw_slider.value = 0


# =========================
# GROUND SLIDER
# =========================

@ground_slider.on_update
def _(_):
    z = -ground_slider.value
    ground_handle.points = make_grid(z)


# =========================
# FRAME UPDATE
# =========================

def set_frame(i):

    pos = traj[i]
    quat = quats[i]

    img = imageio.imread(f"{IMG_DIR}/color_{i:05d}.jpg")
    img_panel.image = img

    rot = R.from_quat(quat)

    forward = rot.apply([0, 0, 0.5])
    up = rot.apply([0, -1, 0])

    if active_client:
        active_client.camera.position = pos - forward
        active_client.camera.look_at = pos
        active_client.camera.up_direction = up

    cam_frustum.position = pos
    cam_frustum.wxyz = (quat[3], quat[0], quat[1], quat[2])

    if i > 1:
        segs = np.stack([traj[:i-1], traj[1:i]], axis=1)
        trail.points = segs


@slider.on_update
def _(_):
    set_frame(slider.value)


@play_btn.on_click
def _(_):
    global playing
    playing = not playing


print("👉 http://localhost:8080")


# =========================
# autoplay
# =========================

update_world_axes()
set_frame(0)

import numpy as np
from scipy.spatial import cKDTree
import plotly.graph_objects as go


def plot_topdown_points(points, traj, z_thresh=-0.55,
                        radius=0.08, min_neighbors=4):
    """
    Interactive 3D SLAM visualization (Plotly).

    Features:
      • floor filtering
      • radius outlier removal
      • 3D trajectory
      • legend click toggles visibility
      • smooth rotate/zoom
      • starts in isometric top-down view
    """

    # -------------------------
    # floor slice
    # -------------------------
    mask = points[:, 2] < z_thresh
    pts = points[mask]

    print(f"Before filtering: {len(pts)} points")

    # -------------------------
    # remove isolated noise (in XY only)
    # -------------------------
    tree = cKDTree(pts[:, :2])
    neighbors = tree.query_ball_point(pts[:, :2], r=radius)
    keep_mask = np.array([len(n) >= min_neighbors for n in neighbors])

    pts = pts[keep_mask]

    print(f"After filtering:  {len(pts)} points")

    traj3d = traj[:, :3]

    # -------------------------
    # plotly 3D figure
    # -------------------------
    fig = go.Figure()

    # floor points (GPU accelerated)
    fig.add_trace(go.Scatter3d(
        x=pts[:, 0],
        y=pts[:, 1],
        z=pts[:, 2],
        mode="markers",
        name="Floor points",
        marker=dict(
            size=0.5,
            color="black",
            opacity=0.8
        )
    ))

    # trajectory line
    fig.add_trace(go.Scatter3d(
        x=traj3d[:, 0],
        y=traj3d[:, 1],
        z=traj3d[:, 2],
        mode="lines",
        name="Trajectory",
        line=dict(
            color="red",
            width=1
        )
    ))

    # -------------------------
    # camera: isometric top-ish view
    # -------------------------
    camera = dict(
        eye=dict(x=0.01, y=0.01, z=3.0),  # mostly above
        up=dict(x=0, y=1, z=0)
    )

    fig.update_layout(
        title="3D SLAM map + trajectory",
        template="plotly_white",
        width=900,
        height=700,
        showlegend=True,
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="data",   # equal scaling
            camera=camera
        )
    )

    fig.show()


points = BASE_ROT.apply(points_raw)

plot_topdown_points(points, traj)

while True:
    if playing:
        slider.value = (slider.value + 1) % len(traj)
    time.sleep(1/FPS)


