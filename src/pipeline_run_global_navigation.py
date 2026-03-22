import os, re, math, json, heapq
import numpy as np
import cv2
import scipy.io as sio
from collections import deque
from skimage.morphology import dilation, diamond, disk
from pathlib import Path

# =================================================
# Config (repo-relative, consistent)
# =================================================

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# ---------------------------
# Raw frames
# ---------------------------
RGB_DIR = DATA / "raw/final-recording-dataset-run2-2/rgb"


# ---------------------------
# Temp navigation outputs
# ---------------------------
NAV_OUT_DIR = DATA / "results/temp-navigation-out"
LOG_PATH = NAV_OUT_DIR / "replay_nav_log.txt"
OBJECTS_JSON = NAV_OUT_DIR / "world_objects.json"
MAP_ASC = NAV_OUT_DIR / "map_points_RUN2_NOTREE.asc"
B_TO_A_MAT = NAV_OUT_DIR / "B_to_A_transform.mat"
NAV_IMG_DIR = NAV_OUT_DIR / "nav_frames"

# ---------------------------
# ORB-SLAM outputs
# ---------------------------
SLAM_DIR = DATA / "results/orbslam3-slam-results"

CAMTRAJ_TXT = NAV_OUT_DIR / "CameraTrajectory.txt"


# ---------------------------
# MediaPipe guidance
# ---------------------------
GUIDANCE_DIR = DATA / "results/mediapipe-local-guidance"

LOCAL_JSONL_PATH = GUIDANCE_DIR / "local_output.jsonl"


def build_rgb_list(rgb_dir, start_num=3360, prefix="color_", exts=(".jpg", ".png", ".jpeg")):
    pat = re.compile(rf"^{re.escape(prefix)}(\d+)\.({'|'.join([e.lstrip('.') for e in exts])})$", re.IGNORECASE)
    nums, paths = [], []
    for fn in os.listdir(rgb_dir):
        m = pat.match(fn)
        if not m:
            continue
        n = int(m.group(1))
        if n >= start_num:
            nums.append(n)
            paths.append(os.path.join(rgb_dir, fn))
    if not nums:
        return [], []
    ord_idx = np.argsort(nums)
    nums = [nums[i] for i in ord_idx]
    paths = [paths[i] for i in ord_idx]
    return nums, paths

def compute_turn_text(px, py, yaw, path_ij, xg, yg, lookahead=12, fwd_deg=25.0, back_deg=110.0):
    if path_ij is None or len(path_ij) < 2:
        return ""
    k = min(int(lookahead), len(path_ij) - 1)
    i2, j2 = path_ij[k]
    tx = float(xg[int(i2)])
    ty = float(yg[int(j2)])
    ang_to = math.atan2(ty - py, tx - px)
    d = angle_wrap(ang_to - float(yaw))
    ad = abs(d)
    if ad <= math.radians(float(fwd_deg)):
        return "forward"
    if ad >= math.radians(float(back_deg)):
        return "backward"
    return "right" if d > 0 else "left"

def load_transform(mat_path):
    d = sio.loadmat(mat_path)
    sc = float(np.array(d.get("sc", 1.0)).squeeze())
    R = np.array(d["R"], dtype=float)
    t = np.array(d["t"], dtype=float).reshape(3, 1)
    return sc, R, t

def read_asc(path_asc):
    m = np.loadtxt(path_asc)
    if m.shape[1] < 7:
        raise RuntimeError("ASC must have >=7 cols: X Y Z R G B SF")
    xyz = m[:, 0:3].astype(float)
    sf = m[:, 6].astype(int)
    return xyz, sf

def compute_Rz_from_two_points(P1_world, P2_world, t0):
    P1 = np.array(P1_world, dtype=float) - t0
    P2 = np.array(P2_world, dtype=float) - t0
    v = P2 - P1
    v_xy = v[0:2]
    nv = np.linalg.norm(v_xy)
    if nv < 1e-9:
        raise RuntimeError("Picked points define near-zero XY direction.")
    v_xy = v_xy / nv
    theta = math.atan2(v_xy[0], v_xy[1])
    Rz = np.array(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    return Rz

def build_2d_map_from_asc(
    path_asc,
    P1_world,
    P2_world,
    a=0.02,
    density=1,
    ground_band=0.04,
    low_frac=0.02,
    low_min_n=300,
    inflate_px=1,
):
    xyz, sf = read_asc(path_asc)
    idx0 = np.where(sf == 1)[0]
    if idx0.size == 0:
        raise RuntimeError("No trajectory points (sf==1) in ASC.")
    t0 = xyz[idx0[0], :]
    xyz_shift = xyz - t0
    Rz = compute_Rz_from_two_points(P1_world, P2_world, t0)
    xyz_aligned = (Rz @ xyz_shift.T).T
    cloud_all = xyz_aligned[sf == 0, :]

    xmin = float(np.min(xyz_aligned[:, 0]))
    ymin = float(np.min(xyz_aligned[:, 1]))
    zmin = float(np.min(xyz_aligned[:, 2]))

    ix = np.floor((cloud_all[:, 0] - xmin) / a).astype(int) + 1
    iy = np.floor((cloud_all[:, 1] - ymin) / a).astype(int) + 1
    iz = np.floor((cloud_all[:, 2] - zmin) / a).astype(int) + 1

    nx = int(np.max(ix))
    ny = int(np.max(iy))
    nz = int(np.max(iz))

    ix0 = ix - 1
    iy0 = iy - 1
    iz0 = iz - 1
    lin = (ix0 * (ny * nz) + iy0 * nz + iz0).astype(np.int64)
    cnt = np.bincount(lin, minlength=nx * ny * nz)
    occ0 = cnt.reshape((nx, ny, nz)) >= density

    occ_idx = np.argwhere(occ0)
    if occ_idx.size == 0:
        raise RuntimeError("No occupied voxels with current density threshold.")
    k0 = occ_idx[:, 2] + 1

    n_low = max(low_min_n, int(math.ceil(low_frac * len(k0))))
    ordk = np.argsort(k0)
    ordk = ordk[: min(n_low, len(ordk))]
    k_low = k0[ordk]
    ground_k = int(np.clip(int(round(np.mean(k_low))), 1, nz))
    band_k = int(round(ground_band / a))
    k_hi = min(nz, ground_k + band_k)
    if k_hi >= nz:
        raise RuntimeError("Ground band reaches top. Reduce ground_band or check data scale.")

    obstacle2d_raw = np.any(occ0[:, :, k_hi:], axis=2)
    mask2 = obstacle2d_raw.copy()
    if inflate_px > 0:
        mask2 = dilation(mask2, diamond(inflate_px))

    xg = (np.arange(nx) * a + xmin).astype(float)
    yg = (np.arange(ny) * a + ymin).astype(float)
    return mask2, xg, yg, a, t0, Rz

def key_candidates(cls):
    a = cls
    b = cls.replace("-", "_")
    c = cls.replace("_", "-")
    out = []
    for k in [a, b, c]:
        if k not in out:
            out.append(k)
    return out

def parse_objects_to_map(
    objects_json,
    B_to_A_mat,
    t0,
    Rz,
    keep_classes,
    ct2_keep_idx,
    USE_SCALE=True,
    FIX_OBJECT_AXES=True,
    PIN_OBJECT_ORIGIN_TO_MAP=True,
    ALIGN_OBJECT_AXES_TO_MAP=True,
    x_offset=-0.4,
    y_offset=0.0,
    z_offset=-0.45,
):
    objs = json.loads(open(objects_json, "r", encoding="utf-8").read())
    sc, R, t = load_transform(B_to_A_mat)
    if not USE_SCALE:
        sc = 1.0

    Rx = sc * R
    if FIX_OBJECT_AXES:
        Rx = np.vstack([Rx[0, :], Rx[2, :], -Rx[1, :]])
    R_obj_map = Rz @ Rx

    if ALIGN_OBJECT_AXES_TO_MAP:
        Rcorr = R_obj_map.T
    else:
        Rcorr = np.eye(3)

    O_obj_A = t.reshape(3, 1)
    if FIX_OBJECT_AXES:
        O_obj_A = np.array([[O_obj_A[0, 0]], [O_obj_A[2, 0]], [-O_obj_A[1, 0]]], dtype=float)
    O_obj_map = (Rz @ ((O_obj_A.reshape(1, 3) - t0.reshape(1, 3)).T)).T.squeeze()
    if not PIN_OBJECT_ORIGIN_TO_MAP:
        O_obj_map = np.zeros(3)

    O_user = np.array([x_offset, y_offset, z_offset], dtype=float)

    centers_map, classes, labels = [], [], []
    for cls in keep_classes:
        arr = None
        for k in key_candidates(cls):
            if k in objs and objs[k]:
                arr = objs[k]
                break
        if arr is None:
            continue

        centers, ns, spreads = [], [], []
        for c in arr:
            if not isinstance(c, dict) or "center" not in c:
                continue
            ctr = np.array(c["center"], dtype=float).reshape(-1)
            if ctr.size < 3:
                continue
            centers.append(ctr[:3])
            ns.append(float(c.get("n", np.nan)))
            spreads.append(float(c.get("spread_med", np.nan)))

        if len(centers) == 0:
            continue

        centers = np.vstack(centers)
        ns = np.array(ns, dtype=float)
        spreads = np.array(spreads, dtype=float)

        if cls == "canned-tomato-2":
            if centers.shape[0] < ct2_keep_idx:
                continue
            pick = ct2_keep_idx - 1
            label = "canned-tomato-2#2"
        else:
            ns2 = ns.copy()
            sp2 = spreads.copy()
            ns2[np.isnan(ns2)] = -np.inf
            sp2[np.isnan(sp2)] = np.inf
            pick = int(np.argmax(ns2 - 1e3 * sp2))
            label = f"{cls} ({int(ns[pick])})" if np.isfinite(ns[pick]) else cls

        pB = centers[pick, :].reshape(3, 1)
        pA = sc * (R @ pB) + t
        if FIX_OBJECT_AXES:
            pA = np.array([[pA[0, 0]], [pA[2, 0]], [-pA[1, 0]]], dtype=float)

        p_map3 = (Rz @ ((pA.reshape(1, 3) - t0.reshape(1, 3)).T)).T.squeeze()
        p_map3 = p_map3 - O_obj_map
        p_map3 = (Rcorr @ p_map3.reshape(3, 1)).reshape(3)
        p_map3 = p_map3 + O_user

        centers_map.append(p_map3)
        classes.append(cls)
        labels.append(label)

    if len(centers_map) == 0:
        raise RuntimeError("No objects parsed into map.")
    return np.vstack(centers_map), np.array(classes, dtype=str), np.array(labels, dtype=str)

def load_camera_trajectory_txt(path_txt, start_idx_1based=1):
    ts, q = [], []
    with open(path_txt, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.split()
            if len(parts) < 8:
                continue
            t = float(parts[0])
            qx = float(parts[4]); qy = float(parts[5]); qz = float(parts[6]); qw = float(parts[7])
            ts.append(t)
            q.append([qx, qy, qz, qw])
    if len(ts) < 2:
        raise RuntimeError("CameraTrajectory.txt has too few valid rows")
    ts = np.array(ts, dtype=float)
    q = np.array(q, dtype=float)
    start0 = int(start_idx_1based) - 1
    if start0 < 0:
        start0 = 0
    if start0 >= len(ts):
        raise RuntimeError("start_idx_1based exceeds trajectory length")
    return ts[start0:], q[start0:]

def quat_normalize(q):
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    n = np.maximum(n, 1e-12)
    return q / n

def quat_slerp(q0, q1, t):
    q0 = q0.astype(float)
    q1 = q1.astype(float)
    q0 = q0 / max(1e-12, float(np.linalg.norm(q0)))
    q1 = q1 / max(1e-12, float(np.linalg.norm(q1)))
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        out = q0 + t * (q1 - q0)
        out = out / max(1e-12, float(np.linalg.norm(out)))
        return out
    theta0 = math.acos(dot)
    sin0 = math.sin(theta0)
    theta = theta0 * t
    s0 = math.sin(theta0 - theta) / sin0
    s1 = math.sin(theta) / sin0
    out = s0 * q0 + s1 * q1
    out = out / max(1e-12, float(np.linalg.norm(out)))
    return out

def quat_to_rotmat(q):
    qx, qy, qz, qw = q
    xx = qx*qx; yy = qy*qy; zz = qz*qz
    xy = qx*qy; xz = qx*qz; yz = qy*qz
    wx = qw*qx; wy = qw*qy; wz = qw*qz
    R = np.array([
        [1 - 2*(yy + zz), 2*(xy - wz),     2*(xz + wy)],
        [2*(xy + wz),     1 - 2*(xx + zz), 2*(yz - wx)],
        [2*(xz - wy),     2*(yz + wx),     1 - 2*(xx + yy)],
    ], dtype=float)
    return R

def rotmat_to_rpy(R):
    r11, r12, r13 = float(R[0,0]), float(R[0,1]), float(R[0,2])
    r21, r22, r23 = float(R[1,0]), float(R[1,1]), float(R[1,2])
    r31, r32, r33 = float(R[2,0]), float(R[2,1]), float(R[2,2])
    pitch = math.asin(max(-1.0, min(1.0, -r31)))
    cp = math.cos(pitch)
    if abs(cp) < 1e-9:
        roll = 0.0
        yaw = math.atan2(-r12, r22)
    else:
        roll = math.atan2(r32, r33)
        yaw = math.atan2(r21, r11)
    return roll, pitch, yaw

def xy_to_ij(x, y, xg, yg, a):
    i = int(round((x - xg[0]) / a))
    j = int(round((y - yg[0]) / a))
    if i < 0 or i >= len(xg) or j < 0 or j >= len(yg):
        return None
    return i, j

def xy_to_ij_clamped(x, y, xg, yg, a):
    i = int(round((x - xg[0]) / a))
    j = int(round((y - yg[0]) / a))
    i = 0 if i < 0 else (len(xg) - 1 if i >= len(xg) else i)
    j = 0 if j < 0 else (len(yg) - 1 if j >= len(yg) else j)
    return i, j

def apply_map_flip_y(mask2, xg, yg, obj_centers_map, traj_xy):
    y_min, y_max = float(yg[0]), float(yg[-1])
    mask2 = np.flip(mask2, axis=1)
    yg = (y_min + y_max) - yg[::-1]
    obj_centers_map[:, 1] = (y_min + y_max) - obj_centers_map[:, 1]
    traj_xy[:, 1] = (y_min + y_max) - traj_xy[:, 1]
    return mask2, xg, yg, obj_centers_map, traj_xy

def load_intrinsics_from_yaml(base_dir):
    for fn in ["camera.yaml", "camera.yml"]:
        p = os.path.join(base_dir, fn)
        if os.path.exists(p):
            fs = cv2.FileStorage(p, cv2.FILE_STORAGE_READ)
            if not fs.isOpened():
                continue
            fx = fs.getNode("Camera.fx").real()
            w = fs.getNode("Camera.width").real()
            fs.release()
            if fx > 0:
                return float(fx), int(round(w)) if w > 0 else None
    return None

def fov_from_intrinsics(fx, width):
    return float(2.0 * math.atan2(width, 2.0 * fx))

def draw_fov_overlay(nav_img, px, py, yaw, hfov, r_vis_m, xg, yg, a, dim_outside=0.35, n_arc=60):
    ij = xy_to_ij(px, py, xg, yg, a)
    if ij is None:
        return nav_img
    ci, cj = ij
    rr = int(round(r_vis_m / a))
    if rr <= 1:
        return nav_img
    ang0 = yaw - 0.5 * hfov
    ang1 = yaw + 0.5 * hfov
    angles = np.linspace(ang0, ang1, n_arc, dtype=float)
    pts = [[ci, cj]]
    for th in angles:
        x = px + r_vis_m * math.cos(th)
        y = py + r_vis_m * math.sin(th)
        i2, j2 = xy_to_ij_clamped(x, y, xg, yg, a)
        pts.append([i2, j2])
    poly = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
    h, w = nav_img.shape[:2]
    fmask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(fmask, [poly], 255)
    out = (nav_img.astype(np.float32) * dim_outside).astype(np.uint8)
    out[fmask == 255] = nav_img[fmask == 255]
    cv2.polylines(out, [poly], True, (255, 255, 255), 1, lineType=cv2.LINE_AA)
    return out

def xy_to_ij_safe(x, y, xg, yg, a):
    i = int(round((x - xg[0]) / a))
    j = int(round((y - yg[0]) / a))
    if i < 0 or j < 0 or i >= len(xg) or j >= len(yg):
        return None
    return (i, j)

def astar_8n_circle(mask, start_ij, ti, tj, rr, max_expand=200000):
    h, w = mask.shape
    sx, sy = start_ij
    if sx < 0 or sy < 0 or sx >= h or sy >= w:
        return None
    if mask[sx, sy]:
        return None

    def is_goal(x, y):
        dx = x - ti
        dy = y - tj
        return dx * dx + dy * dy <= rr * rr

    def h_octile(x, y):
        dx = abs(x - ti)
        dy = abs(y - tj)
        dmin = dx if dx < dy else dy
        dmax = dx if dx > dy else dy
        return (dmax - dmin) + 1.41421356237 * dmin

    pq = []
    heapq.heappush(pq, (h_octile(sx, sy), (sx, sy)))
    came_from = {}
    g_cost = {(sx, sy): 0.0}

    neigh = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    neigh_cost = [1.0,1.0,1.0,1.0,1.41421356237,1.41421356237,1.41421356237,1.41421356237]

    expanded = 0

    while pq:
        _, (cx, cy) = heapq.heappop(pq)

        if is_goal(cx, cy):
            path = [(cx, cy)]
            while (cx, cy) in came_from:
                cx, cy = came_from[(cx, cy)]
                path.append((cx, cy))
            path.reverse()
            return path

        expanded += 1
        if expanded > max_expand:
            break

        gc = g_cost[(cx, cy)]
        for (dx, dy), dc in zip(neigh, neigh_cost):
            nx, ny = cx + dx, cy + dy
            if nx < 0 or ny < 0 or nx >= h or ny >= w:
                continue
            if mask[nx, ny]:
                continue
            ng = gc + dc
            k = (nx, ny)
            if k not in g_cost or ng < g_cost[k]:
                g_cost[k] = ng
                came_from[k] = (cx, cy)
                heapq.heappush(pq, (ng + h_octile(nx, ny), (nx, ny)))

    return None

def angle_wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

def is_intersect_reachable(px, py, rx, tx, ty, rt):
    return math.hypot(px - tx, py - ty) <= (rx + rt)

def is_facing(px, py, yaw, tx, ty, tol_rad):
    ang = math.atan2(ty - py, tx - px)
    return abs(angle_wrap(ang - yaw)) <= tol_rad

def draw_reach_and_status(nav_img, px, py, yaw, tgt_xy, tgt_r, reached_now, facing_now, xg, yg, a, view_tol_rad):
    ijp = xy_to_ij(px, py, xg, yg, a)
    if ijp is None:
        return nav_img
    ip, jp = ijp
    rp = int(round(0.1 / a))
    cv2.circle(nav_img, (ip, jp), max(2, rp), (255, 200, 80), -1, cv2.LINE_AA)

    if tgt_xy is None:
        txt = f"REACHED:0  FACING:0"
        cv2.rectangle(nav_img, (8, 8), (430, 98), (0, 0, 0), -1)
        cv2.putText(nav_img, txt, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2, cv2.LINE_AA)
        return nav_img

    tx, ty = float(tgt_xy[0]), float(tgt_xy[1])
    ijt = xy_to_ij(tx, ty, xg, yg, a)
    if ijt is not None:
        it, jt = ijt
        rr_h = int(round(0.1 / a))
        rr_t = int(round(float(tgt_r) / a))
        col = (80, 200, 80) if reached_now else (80, 80, 220)
        cv2.circle(nav_img, (ip, jp), max(2, rr_h), col, 2, cv2.LINE_AA)
        cv2.circle(nav_img, (it, jt), max(2, rr_t), col, 2, cv2.LINE_AA)
        cv2.line(nav_img, (ip, jp), (it, jt), (200, 200, 200), 1, cv2.LINE_AA)

    ang_to = math.atan2(ty - py, tx - px)
    dang = angle_wrap(ang_to - yaw)
    d = math.hypot(tx - px, ty - py)

    txt1 = f"REACHED:{int(reached_now)}  FACING:{int(facing_now)}"
    txt2 = f"d={d:.3f}m  ang={math.degrees(dang):.1f}deg  tol={math.degrees(view_tol_rad):.1f}"
    cv2.rectangle(nav_img, (8, 8), (620, 98), (0, 0, 0), -1)
    c1 = (80, 200, 80) if reached_now else (220, 220, 220)
    c2 = (80, 200, 80) if facing_now else (220, 220, 220)
    cv2.putText(nav_img, txt1, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (220, 220, 220), 2, cv2.LINE_AA)
    cv2.putText(nav_img, "reach", (310, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, c1, 2, cv2.LINE_AA)
    cv2.putText(nav_img, "face", (420, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, c2, 2, cv2.LINE_AA)
    cv2.putText(nav_img, txt2, (16, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
    return nav_img

class ObjectState:
    def __init__(self, name, pos_xy):
        self.name = name
        self.pos = np.array(pos_xy, dtype=float)
        self.grabbed = False
        self.stoved = False
    @property
    def complete(self):
        return self.stoved

def choose_forward_variant(traj_xy, quatB, RB2A, Rz, FIX_OBJECT_AXES, flip_y, prefer_mode, fwd_axis_id, n_eval=250, eps=1e-9):
    axes = [
        np.array([1.0, 0.0, 0.0], dtype=float),
        np.array([0.0, 1.0, 0.0], dtype=float),
        np.array([0.0, 0.0, 1.0], dtype=float),
    ]
    base_axis = axes[int(fwd_axis_id) % 3]
    modes = [(False, +1.0), (False, -1.0), (True, +1.0), (True, -1.0)]
    if prefer_mode is not None and 0 <= prefer_mode < len(modes):
        return modes[prefer_mode], base_axis
    n = traj_xy.shape[0]
    m = min(n - 1, int(n_eval))
    if m <= 2:
        return (False, +1.0), base_axis
    idxs = np.linspace(0, n - 2, m).astype(int)
    best_score = -1e18
    best = (False, +1.0)
    for use_T, sgn in modes:
        score = 0.0
        cnt = 0
        for k in idxs:
            v = traj_xy[k + 1] - traj_xy[k]
            nv = float(np.linalg.norm(v))
            if nv < 1e-6:
                continue
            v = v / nv
            Rcb = quat_to_rotmat(quatB[k])
            Ruse = Rcb.T if use_T else Rcb
            fwdB = (Ruse @ (sgn * base_axis)).astype(float)
            fwdA = RB2A @ fwdB
            if FIX_OBJECT_AXES:
                fwdA = np.array([fwdA[0], fwdA[2], -fwdA[1]], dtype=float)
            fwdM = Rz @ fwdA
            if flip_y:
                fwdM[1] *= -1.0
            f = fwdM[0:2]
            nf = float(np.linalg.norm(f))
            if nf < eps:
                continue
            f = f / nf
            score += float(np.dot(f, v))
            cnt += 1
        score = score / cnt if cnt > 0 else -1e18
        if score > best_score:
            best_score = score
            best = (use_T, sgn)
    return best, base_axis

def read_traj_from_asc_sf1(path_asc, start_idx_1based=1):
    xyz, sf = read_asc(path_asc)
    traj_world = xyz[sf == 1, :]
    start0 = int(start_idx_1based) - 1
    if start0 < 0:
        start0 = 0
    if start0 >= traj_world.shape[0]:
        raise RuntimeError("ASC sf==1 trajectory shorter than start index")
    return traj_world[start0:, :]

def build_rgb_times_from_camtraj(tsB, rgb_nums, fps):
    rgb_nums = np.array(rgb_nums, dtype=float)
    return float(tsB[0]) + (rgb_nums - float(rgb_nums[0])) / float(fps)

def expand_traj_with_cam_times(traj_map_base, tsB, qB, t_rgb):
    M = traj_map_base.shape[0]
    if tsB.shape[0] != M:
        raise RuntimeError(f"Length mismatch: ASC traj={M} vs CameraTrajectory(after start)={tsB.shape[0]}")
    N = t_rgb.shape[0]
    pos_xy = np.zeros((N, 2), dtype=float)
    quat = np.zeros((N, 4), dtype=float)
    seg_id = np.full((N,), -1, dtype=int)
    for i in range(N):
        t = float(t_rgb[i])
        if t <= float(tsB[0]):
            pos_xy[i] = traj_map_base[0, 0:2]
            quat[i] = qB[0]
            seg_id[i] = -1
            continue
        if t >= float(tsB[-1]):
            pos_xy[i] = traj_map_base[-1, 0:2]
            quat[i] = qB[-1]
            seg_id[i] = -1
            continue
        k = int(np.searchsorted(tsB, t, side="right") - 1)
        k = max(0, min(k, M - 2))
        t0 = float(tsB[k]); t1 = float(tsB[k + 1])
        a = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        pos_xy[i] = (1.0 - a) * traj_map_base[k, 0:2] + a * traj_map_base[k + 1, 0:2]
        quat[i] = quat_slerp(qB[k], qB[k + 1], float(a))
        seg_id[i] = k
    return pos_xy, quat, seg_id

def report_insert_segments(seg_id, tsB, start_idx_1based, max_lines=60):
    valid = seg_id[seg_id >= 0]
    if valid.size == 0:
        print("No interpolation segments used (all RGB times clamped to ends).")
        return
    M = tsB.shape[0]
    counts = np.zeros((M - 1,), dtype=int)
    for k in valid:
        if 0 <= k < M - 1:
            counts[k] += 1
    lines = []
    total_extra = 0
    for k in range(M - 1):
        c = int(counts[k])
        if c <= 1:
            continue
        extra = c - 1
        total_extra += extra
        row_global = int(start_idx_1based + k)
        lines.append((extra, k, row_global, float(tsB[k]), float(tsB[k + 1]), c))
    lines.sort(reverse=True, key=lambda x: x[0])
    print(f"[INSERT REPORT] total_extra_frames={total_extra}")
    shown = 0
    for extra, k, row_global, t0, t1, c in lines:
        print(f"  seg k={k} (CameraTrajectory row ~{row_global})  dt={t1-t0:.6f}s  rgb_in_seg={c}  insert_extra={extra}")
        shown += 1
        if shown >= int(max_lines):
            break

def rot_B_to_map_from_quat(q, RB2A, Rz, FIX_OBJECT_AXES, flip_y, use_T):
    Rcb = quat_to_rotmat(q)
    Ruse = Rcb.T if use_T else Rcb
    R_B_to_A = RB2A @ Ruse
    if FIX_OBJECT_AXES:
        S = np.array([[1.0, 0.0, 0.0],
                      [0.0, 0.0, 1.0],
                      [0.0,-1.0, 0.0]], dtype=float)
        R_B_to_A = S @ R_B_to_A
    R_B_to_M = Rz @ R_B_to_A
    if flip_y:
        Fy = np.array([[1.0, 0.0, 0.0],
                       [0.0,-1.0, 0.0],
                       [0.0, 0.0, 1.0]], dtype=float)
        R_B_to_M = Fy @ R_B_to_M
    return R_B_to_M

def load_local_output_jsonl(path_jsonl):
    recs = {}
    with open(path_jsonl, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                o = json.loads(s)
            except Exception:
                continue
            if not isinstance(o, dict):
                continue
            if "frame_id" not in o:
                continue
            try:
                fid = int(o["frame_id"])
            except Exception:
                continue
            recs[fid] = o
    return recs

def get_local_record_for_rgbnum(local_recs, rgb_num, offset, last_record):
    lf = int(rgb_num) - int(offset)
    candidates = [lf, lf + 1, lf - 1]
    for c in candidates:
        if c in local_recs:
            return local_recs[c], c, lf
    if last_record is not None:
        return last_record, None, lf
    return None, None, lf

def normalize_state_str(s):
    if not isinstance(s, str):
        return None
    t = s.strip()
    if not t:
        return None
    return t.upper()

def normalize_task_str(s):
    if not isinstance(s, str):
        return None
    t = s.strip()
    if not t:
        return None
    t = t.replace("_", "-").lower()
    return t

def task_matches(raw_task, canonical_task):
    rt = normalize_task_str(raw_task)
    if rt is None:
        return False
    cands = [canonical_task, canonical_task.replace("-", "_"), canonical_task.replace("_", "-")]
    cands = [normalize_task_str(x) for x in cands if isinstance(x, str)]
    return rt in cands


def main():
    rgb_dir = RGB_DIR
    path_asc = MAP_ASC
    objects_json = OBJECTS_JSON
    B_to_A_mat = B_TO_A_MAT
    camtraj_txt = CAMTRAJ_TXT
    log_path = LOG_PATH
    local_jsonl_path = LOCAL_JSONL_PATH

    if not os.path.exists(local_jsonl_path):
        alt = "/mnt/data/local_output.jsonl"
        if os.path.exists(alt):
            local_jsonl_path = alt

    NAV_IMG_DIR.mkdir(parents=True, exist_ok=True)

    P1_world = [-1.049327, 2.427329, 1.472126]
    P2_world = [-1.281422, 2.461088, 1.469897]

    NAV_W = 1400
    NAV_H = 1400
    PANEL_W = 420

    VIEW_TOL_DEG = 75.0
    VIEW_TOL = math.radians(VIEW_TOL_DEG)

    a = 0.02
    density = 1
    ground_band = 0.04
    low_frac = 0.02
    low_min_n = 300
    inflate_px = 1

    keep_classes = ["pot", "salt", "canned-tomato-1", "canned-tomato-2", "spoon-big", "pasta", "stove-area"]
    ct2_keep_idx = 2

    USE_SCALE = True
    FIX_OBJECT_AXES = True
    PIN_OBJECT_ORIGIN_TO_MAP = True
    ALIGN_OBJECT_AXES_TO_MAP = True

    x_offset = -0.4
    y_offset = 0.3
    z_offset = -0.45

    traj_offset_x = -0.25

    r_human_intersect = 0.1
    r_human_reach = 0.1
    inflate_extra = 0.02

    r_object = {
        "pot": 0.7,
        "salt": 0.7,# fixed
        "canned-tomato-1": 0.8,
        "canned-tomato-2": 0.7,# fixed
        "spoon-big": 0.8,# fixed
        "pasta": 0.7, # fixed
        "stove-area": 0.85, # fixed 0.75
    }

    task_objects = ["pot", "canned-tomato-1", "pasta", "salt", "canned-tomato-2", "spoon-big"]
    stove_name = "stove-area"

    rgb_start = 3360
    traj_start_1based = 3360
    local_offset = -1

    fps = 20.0
    trail_keep_sec = 5.0
    r_vis_m = 1.5

    flip_y = True

    local_recs = {}
    if local_jsonl_path is not None and os.path.exists(local_jsonl_path):
        local_recs = load_local_output_jsonl(local_jsonl_path)

    aligned_state_path = NAV_OUT_DIR / "aligned_local_state_by_rgb.jsonl"

    mask2, xg, yg, a, t0, Rz = build_2d_map_from_asc(
        path_asc, P1_world, P2_world, a=a, density=density, ground_band=ground_band,
        low_frac=low_frac, low_min_n=low_min_n, inflate_px=inflate_px
    )

    obj_centers_map, obj_classes, obj_labels = parse_objects_to_map(
        objects_json, B_to_A_mat, t0=t0, Rz=Rz, keep_classes=keep_classes, ct2_keep_idx=ct2_keep_idx,
        USE_SCALE=USE_SCALE, FIX_OBJECT_AXES=FIX_OBJECT_AXES, PIN_OBJECT_ORIGIN_TO_MAP=PIN_OBJECT_ORIGIN_TO_MAP,
        ALIGN_OBJECT_AXES_TO_MAP=ALIGN_OBJECT_AXES_TO_MAP, x_offset=x_offset, y_offset=y_offset, z_offset=z_offset
    )

    rgb_nums, rgb_paths = build_rgb_list(rgb_dir, start_num=rgb_start)
    if len(rgb_paths) == 0:
        raise RuntimeError("No RGB frames >= rgb_start")

    intr = load_intrinsics_from_yaml(RGB_DIR.parent)

    if intr is None:
        fx = 0.5 * 960 / math.tan(math.radians(60.0) * 0.5)
        width = 960
    else:
        fx, width = intr
        if width is None:
            width = 960
    hfov = fov_from_intrinsics(fx, width)

    traj_world_base = read_traj_from_asc_sf1(path_asc, start_idx_1based=traj_start_1based)
    traj_shift = traj_world_base - t0.reshape(1, 3)
    traj_map_base = (Rz @ traj_shift.T).T
    traj_map_base[:, 0] += traj_offset_x

    tsB, qB = load_camera_trajectory_txt(camtraj_txt, start_idx_1based=traj_start_1based)
    qB = quat_normalize(qB)

    if tsB.shape[0] != traj_map_base.shape[0]:
        raise RuntimeError(f"ASC traj len {traj_map_base.shape[0]} != CameraTrajectory(after start) len {tsB.shape[0]}")

    t_rgb = build_rgb_times_from_camtraj(tsB, rgb_nums, fps)
    traj_xy, quatB_rgb, seg_id = expand_traj_with_cam_times(traj_map_base, tsB, qB, t_rgb)
    report_insert_segments(seg_id, tsB, traj_start_1based, max_lines=80)

    if flip_y:
        mask2, xg, yg, obj_centers_map, traj_xy = apply_map_flip_y(mask2, xg, yg, obj_centers_map, traj_xy)

    rinfl = r_human_reach + inflate_extra
    kk = max(0, int(math.ceil(rinfl / a)))
    mask_planner = mask2.copy()
    if kk > 0:
        mask_planner = dilation(mask_planner, disk(kk))

    walkable_img = ((mask_planner == 0).astype(np.uint8) * 255).T
    _, cc_labels = cv2.connectedComponents(walkable_img, connectivity=8)

    def is_reachable(start_ij, ti, tj, rr):
        if start_ij is None:
            return False
        si, sj = start_ij
        if si < 0 or sj < 0 or si >= mask_planner.shape[0] or sj >= mask_planner.shape[1]:
            return False
        lab = int(cc_labels[sj, si])
        if lab == 0:
            return False
        n = 32
        for k in range(n):
            ang = (2.0 * math.pi * k) / n
            x = int(round(ti + rr * math.cos(ang)))
            y = int(round(tj + rr * math.sin(ang)))
            if x < 0 or y < 0 or x >= mask_planner.shape[0] or y >= mask_planner.shape[1]:
                continue
            if int(cc_labels[y, x]) == lab:
                return True
        if 0 <= tj < mask_planner.shape[1] and 0 <= ti < mask_planner.shape[0]:
            if int(cc_labels[tj, ti]) == lab:
                return True
        return False

    cls_to_idx = {c: i for i, c in enumerate(obj_classes)}
    if stove_name not in cls_to_idx:
        raise RuntimeError("stove-area missing")
    stove_i = cls_to_idx[stove_name]
    task_objects = [c for c in task_objects if c in cls_to_idx]
    if len(task_objects) == 0:
        raise RuntimeError("No task objects available after filtering")

    sc, RB2A, tB2A = load_transform(B_to_A_mat)
    if not USE_SCALE:
        sc = 1.0

    (use_T, sgn), base_axis = choose_forward_variant(traj_xy, quatB_rgb, RB2A, Rz, FIX_OBJECT_AXES, flip_y, None, 2)

    yaw = np.zeros((traj_xy.shape[0],), dtype=float)
    for k in range(traj_xy.shape[0]):
        R_B_to_M = rot_B_to_map_from_quat(quatB_rgb[k], RB2A, Rz, FIX_OBJECT_AXES, flip_y, use_T)
        fwdM = R_B_to_M @ (sgn * base_axis)
        fwdM[0] *= -1.0
        yaw[k] = math.atan2(float(fwdM[1]), float(fwdM[0]))
    yaw = np.unwrap(yaw)

    base_gray = (mask2.astype(np.uint8) * 255).T
    base_bgr = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2BGR)

    objects_state = {}
    for c in task_objects:
        i = cls_to_idx[c]
        objects_state[c] = ObjectState(c, obj_centers_map[i, 0:2])
    stove_xy = obj_centers_map[stove_i, 0:2].astype(float)

    current_k = 0
    current_name = task_objects[current_k]
    carrying_name = None

    win = "NAV"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    trail = deque(maxlen=int(round(trail_keep_sec * fps)))

    last_start_ij = None
    last_target_key = None
    cached_path = None

    REPLAN_EVERY = 6
    REPLAN_START_DELTA_IJ = 2
    FAIL_REPLAN_COOLDOWN = 24
    ASTAR_MAX_EXPAND = 120000

    next_replan_idx = 0

    f_log = open(log_path, "w", encoding="utf-8")
    # f_log.write("voice_instruction_text,timestamp,camera_pose_world(x,y,z,roll,pitch,yaw),rgb_frame_id,grab_flag,place_flag,current_object,current_optimal_path,sonar_frequency,completed_objects\n")

    f_state = open(aligned_state_path, "w", encoding="utf-8")

    last_record = None
    last_state_norm = None
    prev_state_by_task = {}
    was_in_local_mode = False
    consecutive_global_frames = 0
    Back_done = False

    try:
        for idx in range(len(rgb_paths)):
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            px, py = float(traj_xy[idx, 0]), float(traj_xy[idx, 1])
            yw = float(yaw[idx])
            trail.append((px, py))

            R_B_to_M = rot_B_to_map_from_quat(quatB_rgb[idx], RB2A, Rz, FIX_OBJECT_AXES, flip_y, use_T)
            roll, pitch, yaw_rpy = rotmat_to_rpy(R_B_to_M)

            grab_flag = 0
            place_flag = 0

            rgb_num = int(rgb_nums[idx])
            rec, matched_local_id, nominal_local_id = get_local_record_for_rgbnum(local_recs, rgb_num, local_offset, last_record)
            last_record = rec

            raw_state = rec.get("state", None) if isinstance(rec, dict) else None
            raw_task = rec.get("task", None) if isinstance(rec, dict) else None
            state_norm = normalize_state_str(raw_state)

            task_norm = normalize_task_str(raw_task)
            prev_state = prev_state_by_task.get(task_norm, None) if task_norm is not None else None

            holding_now = (state_norm == "HOLDING")
            releasing_now = (state_norm == "RELEASING")
            seeking_now = (state_norm == "SEEKING")

            grab_event = (state_norm == "HOLDING" and prev_state == "GRASPING")
            stove_event = (state_norm == "SEEKING" and prev_state == "RELEASING")

            if task_norm is not None and state_norm is not None:
                prev_state_by_task[task_norm] = state_norm


            if state_norm != last_state_norm and state_norm is not None:
                print(f"[LOCAL STATE] rgb={rgb_num}  local={nominal_local_id}  matched={matched_local_id}  task={raw_task}  state={raw_state}")
                last_state_norm = state_norm

            out_line = {
                "rgb_frame_id": rgb_num,
                "local_frame_id_nominal": int(nominal_local_id),
                "local_frame_id_matched": matched_local_id,
                "task": raw_task,
                "state": raw_state,
                "holding_now": bool(holding_now),
                "releasing_now": bool(releasing_now),
                "seeking_now": bool(seeking_now),
                "grab_event": bool(grab_event),
                "stove_event": bool(stove_event),
            }

            f_state.write(json.dumps(out_line, ensure_ascii=False) + "\n")

            nav_img = base_bgr.copy()

            for name in task_objects:
                st = objects_state[name]
                col = (180, 180, 180)
                if st.complete:
                    col = (80, 200, 80)
                elif st.grabbed:
                    col = (80, 80, 220)
                if name == current_name and current_k < len(task_objects):
                    col = (255, 255, 255)
                ij = xy_to_ij(float(st.pos[0]), float(st.pos[1]), xg, yg, a)
                if ij is not None:
                    cv2.circle(nav_img, (ij[0], ij[1]), max(2, int(round(float(r_object.get(name, 0.6)) / a))), col, 1, cv2.LINE_AA)
                    cv2.circle(nav_img, (ij[0], ij[1]), 3, col, -1, cv2.LINE_AA)

            s_ij = xy_to_ij(float(stove_xy[0]), float(stove_xy[1]), xg, yg, a)
            if s_ij is not None:
                cv2.circle(nav_img, (s_ij[0], s_ij[1]), max(2, int(round(float(r_object.get(stove_name, 0.6)) / a))), (180, 180, 0), 2, cv2.LINE_AA)

            mode = "DONE"
            tgt_txt = "-"
            tgt_xy = None
            tgt_r = None

            if current_k < len(task_objects):
                cur = objects_state[current_name]
                if not cur.grabbed:
                    mode = "GOTO_OBJECT"
                    tgt_txt = current_name
                    tgt_xy = cur.pos
                    tgt_r = float(r_object.get(current_name, 0.6))
                else:
                    mode = "RETURN_STOVE"
                    tgt_txt = stove_name
                    tgt_xy = stove_xy
                    tgt_r = float(r_object.get(stove_name, 0.6))

            reached_now = False
            facing_now = False
            intersect_now = False
            if tgt_xy is not None:
                intersect_now = is_intersect_reachable(px, py, r_human_reach, float(tgt_xy[0]), float(tgt_xy[1]), float(tgt_r))
                reached_now = intersect_now
                facing_now = is_facing(px, py, yw, float(tgt_xy[0]), float(tgt_xy[1]), VIEW_TOL)

            if current_k < len(task_objects):
                cur = objects_state[current_name]
                this_task_is_current = task_matches(raw_task, current_name)

                if (not cur.grabbed) and (not cur.stoved):
                    if this_task_is_current and grab_event:
                        cur.grabbed = True
                        carrying_name = current_name
                        grab_flag = 1

                elif cur.grabbed and (carrying_name == current_name) and (not cur.stoved):
                    place_done = False

                    if this_task_is_current and stove_event:
                        place_done = True
                    else:
                        if releasing_now:
                            place_done = True

                    if place_done:
                        cur.stoved = True
                        cur.grabbed = False
                        carrying_name = None
                        place_flag = 1
                        current_k += 1
                        if current_k < len(task_objects):
                            current_name = task_objects[current_k]
                        last_start_ij = None
                        last_target_key = None
                        cached_path = None



            if tgt_xy is not None:
                start_ij = xy_to_ij_safe(px, py, xg, yg, a)
                target_key = (mode, tgt_txt)
                if start_ij is not None:
                    if target_key != last_target_key:
                        cached_path = None
                        last_start_ij = None
                        last_target_key = target_key
                        next_replan_idx = 0

                    do_replan = False
                    if cached_path is None:
                        do_replan = idx >= next_replan_idx
                    else:
                        if idx >= next_replan_idx and last_start_ij is not None:
                            if abs(start_ij[0] - last_start_ij[0]) >= REPLAN_START_DELTA_IJ or abs(start_ij[1] - last_start_ij[1]) >= REPLAN_START_DELTA_IJ:
                                do_replan = True
                        if idx >= next_replan_idx and (idx - next_replan_idx) % REPLAN_EVERY == 0:
                            do_replan = True

                    if do_replan:
                        ti = int(round((float(tgt_xy[0]) - xg[0]) / a))
                        tj = int(round((float(tgt_xy[1]) - yg[0]) / a))
                        rr = int(math.ceil((tgt_r + r_human_intersect) / a))

                        if is_reachable(start_ij, ti, tj, rr):
                            cached_path = astar_8n_circle(mask_planner, start_ij, ti, tj, rr, max_expand=ASTAR_MAX_EXPAND)
                            last_start_ij = start_ij
                            last_target_key = target_key
                            next_replan_idx = idx + REPLAN_EVERY
                        else:
                            cached_path = None
                            last_start_ij = start_ij
                            last_target_key = target_key
                            next_replan_idx = idx + FAIL_REPLAN_COOLDOWN

            if cached_path is not None and len(cached_path) > 1:
                pts = np.array([[i, j] for (i, j) in cached_path], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(nav_img, [pts], False, (0, 255, 255), 2, cv2.LINE_AA)

            for (tx, ty) in trail:
                ij = xy_to_ij(float(tx), float(ty), xg, yg, a)
                if ij is not None:
                    nav_img[ij[1], ij[0]] = (255, 200, 80)

            nav_img = draw_fov_overlay(nav_img, px, py, yw, hfov, r_vis_m, xg, yg, a, dim_outside=0.35, n_arc=60)
            #nav_img = draw_reach_and_status(nav_img, px, py, yw, tgt_xy, tgt_r, reached_now, facing_now, xg, yg, a, VIEW_TOL)

            panel = np.zeros((nav_img.shape[0], PANEL_W, 3), dtype=np.uint8)
            y0 = 34
            for name in task_objects:
                st = objects_state[name]
                txt = f"{name:16s}  G:{int(st.grabbed)}  S:{int(st.stoved)}"
                col = (200, 200, 200)
                if name == current_name and current_k < len(task_objects):
                    col = (255, 255, 255)
                if st.complete:
                    col = (80, 200, 80)
                elif st.grabbed:
                    col = (80, 80, 220)
                cv2.putText(panel, txt, (12, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
                y0 += 30

            y1 = y0 + 10
            cv2.putText(panel, f"MODE: {mode}", (12, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(panel, f"TARGET: {tgt_txt}", (12, y1 + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(panel, f"VIEW_TOL: +/-{VIEW_TOL_DEG:.1f} deg", (12, y1 + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

            local_nom = int(nominal_local_id)
            local_mat = matched_local_id if matched_local_id is not None else -999999
            st_disp = raw_state if isinstance(raw_state, str) else "-"
            tk_disp = raw_task if isinstance(raw_task, str) else "-"
            cv2.putText(panel, f"LOCAL nominal: {local_nom}", (12, y1 + 118), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(panel, f"LOCAL matched: {local_mat}", (12, y1 + 148), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(panel, f"LOCAL task: {tk_disp}", (12, y1 + 178), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(panel, f"LOCAL state: {st_disp}", (12, y1 + 208), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(panel, f"holding:{int(holding_now)} releasing:{int(releasing_now)}", (12, y1 + 238), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(panel, f"grab_evt:{int(grab_event)} stove_evt:{int(stove_event)}", (12, y1 + 298), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

            if tgt_xy is not None:
                tx, ty = float(tgt_xy[0]), float(tgt_xy[1])
                d = math.hypot(tx - px, ty - py)
                ang_to = math.atan2(ty - py, tx - px)
                dang = angle_wrap(ang_to - yw)
                cv2.putText(panel, f"REACHED:{int(reached_now)}  FACING:{int(facing_now)}", (12, y1 + 268), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1, cv2.LINE_AA)
                cv2.putText(panel, f"d={d:.3f}m  ang={math.degrees(dang):.1f}deg", (12, y1 + 298), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1, cv2.LINE_AA)
                cv2.putText(panel, f"tol={math.degrees(VIEW_TOL):.1f}deg", (12, y1 + 328), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1, cv2.LINE_AA)
            else:
                cv2.putText(panel, "REACHED:0  FACING:0", (12, y1 + 268), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1, cv2.LINE_AA)


            nav_disp = cv2.resize(nav_img, (NAV_W, NAV_H), interpolation=cv2.INTER_NEAREST)
            panel_disp = cv2.resize(panel, (PANEL_W, NAV_H), interpolation=cv2.INTER_NEAREST)
            combo = np.hstack([nav_disp, panel_disp])
            cv2.imshow(win, combo)
            out_path = NAV_IMG_DIR / f"nav_{rgb_num:06d}.png"
            cv2.imwrite(str(out_path), combo)


            ts_out = float(t_rgb[idx])
            cam_pose_str = f"({px:.6f},{py:.6f},0.000000,{roll:.6f},{pitch:.6f},{yaw_rpy:.6f})"

            current_object = current_name if current_k < len(task_objects) else "-"
            if cached_path is None:
                path_str = "-"
            else:
                if len(cached_path) > 200:
                    use_path = cached_path[:200]
                else:
                    use_path = cached_path
                path_str = ";".join([f"{int(i)}:{int(j)}" for (i, j) in use_path])

            voice_instruction_text = compute_turn_text(px, py, yw, cached_path, xg, yg, lookahead=12, fwd_deg=25.0, back_deg=140.0)
            voice_instruction_text = compute_turn_text(px, py, yw, cached_path, xg, yg, lookahead=12, fwd_deg=25.0, back_deg=140.0)

            guide_msg = rec.get("guide_msg", "") if isinstance(rec, dict) else ""
            is_physically_local = intersect_now
            # ==========================================================
            if is_physically_local:
                consecutive_global_frames = 0 
                
                if not was_in_local_mode:
                    if mode == "RETURN_STOVE":
                        voice_instruction_text = f"local mode, arrived at stove area"
                    else :
                        voice_instruction_text = f"local mode, {current_object} is found"
                else:
                    voice_instruction_text = guide_msg
                was_in_local_mode = True
                
            else:
                # === current: global mode ===
                consecutive_global_frames += 1
                
                if was_in_local_mode:
                    if consecutive_global_frames < 5:
                        voice_instruction_text = guide_msg 
                    else:
                        if mode == "RETURN_STOVE" and not Back_done:
                            voice_instruction_text = f"global mode, returning to stove"
                            #Back_done = True
                        else:
                            voice_instruction_text = f"global mode, next target is {task_objects[current_k]}" if current_k + 1 < len(task_objects) else "all tasks completed"
                            #Back_done = False
                        was_in_local_mode = False
                else:
                    pass
            # ==========================================================

            sonar_freq = 0.0
            completed = [name for name in task_objects if objects_state[name].complete]
            completed_str = "[" + ",".join(completed) + "]" if len(completed) > 0 else "[]"

            '''
            f_log.write(
                f"{ts_out:.6f},"
                f"{cam_pose_str},"
                f"{int(rgb_nums[idx])},"
                f"{int(grab_flag)},"
                f"{int(place_flag)},"
                f"{current_object},"
                f"{path_str},"
                
                f"{sonar_freq:.6f},"
                f"{completed_str}\n"

                f"{voice_instruction_text},"
            )
            '''

            f_log.write(f'{{"frame": {rgb_nums[idx]}, "voice": "{voice_instruction_text}"}}\n')

    finally:
        f_log.close()
        f_state.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()