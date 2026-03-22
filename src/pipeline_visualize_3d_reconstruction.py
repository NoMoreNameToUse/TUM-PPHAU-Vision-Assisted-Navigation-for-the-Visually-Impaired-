import numpy as np
import viser
import os
import time
import threading
from scipy.spatial.transform import Rotation as R
from pathlib import Path
import json
from pipeline_voice_navigation import throttled_tts

# =====================================================
# paths (aligned with your project structure)
# =====================================================

BASE_DIR = Path("data/results/orbslam3-slam-results")

TRAJ_PATH = BASE_DIR / "CameraTrajectory.txt"
PLY_PATH = BASE_DIR / "map_points.ply"

OBJ_POINTS_PATH = Path("data/results/temp-navigation-out/dump_obj_aligned_to_map.txt")
OBJ_STATE_PATH  = Path("data/results/temp-navigation-out/points_state_by_frame.txt")

RGB_DIR = Path("data/results/orbslam3-masked-dataset/rgb")

OBJECT_ORDER = ["pot", "canned-tomato-1", "pasta", "salt", "canned-tomato-2", "spoon-big"]
STOVE_NAME = "stove-area"

BASE_ROLL = -105
BASE_PITCH = 3
BASE_YAW = 2
NAV_LOG_PATH = Path("data/results/temp-navigation-out/replay_nav_log.txt")

def load_xyz_ply(path):
    with open(path, "r") as f:
        while "end_header" not in f.readline():
            pass
        return np.loadtxt(f, dtype=np.float32)


def load_traj(path):
    data = np.loadtxt(path)
    ts = data[:, 0].astype(np.float64)
    pos = data[:, 1:4].astype(np.float32)
    quat = data[:, 4:8].astype(np.float32)
    return ts, pos, quat


def load_obj_points_txt(path):
    p = Path(path).expanduser()
    d = {}
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.split()
            if len(parts) < 4:
                continue
            name = parts[0]
            if name in d:
                continue
            x = float(parts[1])
            y = float(parts[2])
            z = float(parts[3])
            d[name] = np.array([x, y, z], dtype=np.float32)
    return d


def load_states_by_frame_txt(path, n_objs):
    p = Path(path).expanduser()
    states = []
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                states.append(None)
                continue
            parts = s.split()
            if len(parts) != n_objs:
                states.append(None)
                continue
            states.append([t.upper() for t in parts])
    return states

def load_nav_log(path):
    data = {}
    with open(path, "r") as f:
        for line in f:
            obj = json.loads(line)
            data[int(obj["frame"])] = obj.get("voice", "")
    return data


def add_box_compat(scene, name, p, size_xyz, color):
    try:
        return scene.add_box(name, center=p, size=size_xyz, color=color)
    except TypeError:
        pass
    try:
        return scene.add_box(name, position=p, size=size_xyz, color=color)
    except TypeError:
        pass
    try:
        return scene.add_box(name, position=p, dimensions=size_xyz, color=color)
    except TypeError:
        pass
    try:
        return scene.add_box(name, center=p, dimensions=size_xyz, color=color)
    except TypeError:
        pass
    raise RuntimeError("viser SceneApi.add_box() signature incompatible; cannot create boxes")


def set_node_pos_compat(node, p):
    if hasattr(node, "center"):
        node.center = p
        return
    if hasattr(node, "position"):
        node.position = p
        return
    if hasattr(node, "translation"):
        node.translation = p
        return
    if hasattr(node, "t"):
        node.t = p
        return
    raise RuntimeError("Unknown node type: cannot set position")


class ViserViewer:
    def __init__(self):
        self.server = viser.ViserServer()
        self.client = None

        @self.server.on_client_connect
        def _(client):
            self.client = client

        FPS = 20.0

        ts_raw, traj_raw, quat_raw = load_traj(TRAJ_PATH)

        base_rot = R.from_euler("xyz", [BASE_ROLL, BASE_PITCH, BASE_YAW], degrees=True)

        pts_raw = load_xyz_ply(PLY_PATH)
        self.points = base_rot.apply(pts_raw)

        traj_raw = base_rot.apply(traj_raw)
        quat_raw = (base_rot * R.from_quat(quat_raw)).as_quat()

        N_VIDEO = len(sorted(Path(RGB_DIR).glob("*")))

        traj_full = np.zeros((N_VIDEO, 3), dtype=np.float32)
        quat_full = np.zeros((N_VIDEO, 4), dtype=np.float32)

        j = 0
        last_pos = traj_raw[0]
        last_quat = quat_raw[0]

        for i in range(N_VIDEO):
            t_video = i / FPS
            while j < len(ts_raw) and ts_raw[j] <= t_video:
                last_pos = traj_raw[j]
                last_quat = quat_raw[j]
                j += 1
            traj_full[i] = last_pos
            quat_full[i] = last_quat

        self.traj = traj_full
        self.quats = quat_full

        self.server.scene.add_point_cloud(
            "map",
            self.points,
            colors=np.full((len(self.points), 3), 0.15),
            point_size=0.005,
        )

        self.trail = self.server.scene.add_line_segments(
            "trajectory",
            points=np.zeros((1, 2, 3), dtype=np.float32),
            colors=(255, 0, 0),
            line_width=2,
        )

        self.frustum = self.server.scene.add_camera_frustum(
            "camera",
            fov=60,
            aspect=640 / 480,
            scale=0.07,
            color=(0, 150, 255),
        )

        self.server.scene.add_frame("origin", axes_length=0.2)

        self.server.scene.add_line_segments(
            "grid",
            points=self.make_grid(-1.6),
            colors=(160, 160, 160),
            line_width=1.0,
        )

        obj_pts = load_obj_points_txt(OBJ_POINTS_PATH)

        self.obj0 = np.stack([obj_pts[name] for name in OBJECT_ORDER], axis=0)
        self.stove = obj_pts[STOVE_NAME].reshape(1, 3)

        self.states_by_frame = load_states_by_frame_txt(OBJ_STATE_PATH, n_objs=len(OBJECT_ORDER))

        self.nav_log = load_nav_log(NAV_LOG_PATH)
        self.tts = throttled_tts

        BOX_SIZE = 0.08

        COLORS = {
            "pot": (1.0, 0.2, 0.2),
            "canned-tomato-1": (0.2, 1.0, 0.2),
            "pasta": (0.2, 0.2, 1.0),
            "salt": (1.0, 1.0, 0.2),
            "canned-tomato-2": (1.0, 0.2, 1.0),
            "spoon-big": (0.2, 1.0, 1.0),
        }

        self.obj_boxes = {}

        for k, name in enumerate(OBJECT_ORDER):
            p = self.obj0[k]
            box = add_box_compat(
                self.server.scene,
                f"obj/{name}",
                p=p,
                size_xyz=(BOX_SIZE, BOX_SIZE, BOX_SIZE),
                color=COLORS[name],
            )
            self.obj_boxes[name] = box

        self.stove_handle = self.server.scene.add_point_cloud(
            "obj/stove-area",
            self.stove,
            colors=np.array([[0.2, 1.0, 0.2]], dtype=np.float32),
            point_size=0.035,
        )

        self.n_frames = int(self.traj.shape[0])
        self.frame_i = 0

        self.ui_play = self.server.gui.add_checkbox("play", initial_value=False)
        self.ui_follow = self.server.gui.add_checkbox("follow_camera", initial_value=True)
        self.ui_fps = self.server.gui.add_slider("play_fps", min=1, max=60, step=1, initial_value=20)
        self.ui_frame = self.server.gui.add_slider("frame", min=0, max=self.n_frames - 1, step=1, initial_value=0)

        def _on_frame(_):
            self.frame_i = int(self.ui_frame.value)
            self.set_frame(self.frame_i, follow_camera=bool(self.ui_follow.value))

        self.ui_frame.on_update(_on_frame)

        def _loop():
            while True:
                if bool(self.ui_play.value):
                    self.frame_i = (self.frame_i + 1) % self.n_frames
                    self.ui_frame.value = int(self.frame_i)
                    self.set_frame(int(self.frame_i), follow_camera=bool(self.ui_follow.value))
                    time.sleep(1.0 / float(self.ui_fps.value))
                else:
                    time.sleep(0.03)

        threading.Thread(target=_loop, daemon=True).start()

        self.set_frame(0, follow_camera=True)

    def make_grid(self, z):
        xs = np.arange(-4, 4, 0.5)
        ys = np.arange(-4, 4, 0.5)
        segs = []
        for x in xs:
            segs.append([[x, ys[0], z], [x, ys[-1], z]])
        for y in ys:
            segs.append([[xs[0], y, z], [xs[-1], y, z]])
        return np.array(segs, dtype=np.float32)

    def set_frame(self, i, follow_camera=True):
        pos = self.traj[i]
        quat = self.quats[i]

        rot = R.from_quat(quat)
        forward = rot.apply([0, 0, 0.5])
        up = rot.apply([0, -1, 0])

        if self.client and follow_camera:
            self.client.camera.position = pos - forward
            self.client.camera.look_at = pos
            self.client.camera.up_direction = up

        if hasattr(self.frustum, "position"):
            self.frustum.position = pos
        self.frustum.wxyz = (quat[3], quat[0], quat[1], quat[2])

        if i > 1:
            segs = np.stack([self.traj[: i - 1], self.traj[1:i]], axis=1)
            self.trail.points = segs

        si = i
        if si < 0:
            si = 0
        if si >= len(self.states_by_frame):
            si = len(self.states_by_frame) - 1

        st = self.states_by_frame[si]
        if st is None:
            return

        for k, name in enumerate(OBJECT_ORDER):
            token = st[k]
            box = self.obj_boxes[name]

            if token == "KEEP":
                set_node_pos_compat(box, self.obj0[k])
                box.visible = True
            elif token == "HIDE":
                box.visible = False
            elif token == "STOVE":
                set_node_pos_compat(box, self.stove[0])
                box.visible = True
            else:
                set_node_pos_compat(box, self.obj0[k])
                box.visible = True
                
        text = self.nav_log.get(i, "")
        if text:
            self.tts(text)



if __name__ == "__main__":
    v = ViserViewer()
    while True:
        time.sleep(1.0)