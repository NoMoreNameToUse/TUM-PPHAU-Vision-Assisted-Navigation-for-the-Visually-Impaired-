from pathlib import Path
import subprocess
import cv2
import time
import numpy as np
import customtkinter as ctk
import colorsys
from pipeline_visualize_3d_reconstruction import ViserViewer
import json

FPS_TARGET = 20
IMAGE_DIR = Path("data/results/orbslam3-masked-dataset/rgb")
SEGINFO_DIR = Path("data/results/yolo-inference-result/segmentation")
VISER_URL = "http://localhost:8080"
DATASET_ROOT = Path("data/results/orbslam3-masked-dataset")
ORB_FEATURE_FILE = Path("data/results/orbslam3-slam-results/orb_features.txt")
ASSOCIATE_FILE = DATASET_ROOT / "associate.txt"
GUIDANCE_JSONL = Path("data/results/mediapipe-local-guidance/local_output.jsonl")
NAVMAP_DIR = Path("data/results/temp-navigation-out/nav_frames")
NAVMAP_GLOB = "nav_*.png"
GUIDANCE_MASK_DIR = Path("data/results/mediapipe-local-guidance/masks")
GUIDANCE_MASK_GLOB = "mask_*.png"

import re

_FRAME_RE = re.compile(r"(\d+)$")

def frame_id_from_stem(stem: str) -> int:
    # works for "img_00000" / "color_00000" / "frame000123" etc.
    m = _FRAME_RE.search(stem)
    if not m:
        raise ValueError(f"Could not parse frame id from stem: {stem}")
    return int(m.group(1))




def load_guidance_jsonl(path: Path) -> dict[int, dict]:
    """
    Returns: {frame_id: entry_dict}
    Expects JSON Lines with keys like: frame_id, state, task, guide_msg, hand_landmarks, task_loc, palm_open, lock_label...
    """
    out: dict[int, dict] = {}
    if not path.exists():
        print(f"[guidance] JSONL not found: {path}")
        return out

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                fid = int(obj.get("frame_id", -1))
                if fid >= 0:
                    out[fid] = obj
            except Exception:
                # ignore bad lines
                continue

    print(f"[guidance] loaded {len(out)} entries from {path}")
    return out


# =====================================================
# ORB Loader
# =====================================================

def parse_features(path):
    frames = {}
    current = None

    with open(path) as f:
        for line in f:
            line = line.strip()

            if line.startswith("FRAME"):
                current = int(line.split()[1])
                frames[current] = []

            elif line.startswith("END"):
                current = None

            elif current is not None:
                parts = line.split()
                x = float(parts[1])
                y = float(parts[2])
                octave = int(parts[3])
                mpid = int(parts[6])
                frames[current].append((x, y, octave, mpid))

    return frames


def parse_associate(path):
    entries = []

    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue

            parts = line.split()
            rgb_rel = parts[1]
            mask_rel = parts[4]
            entries.append((rgb_rel, mask_rel))

    return entries


# =====================================================
# Video player
# =====================================================

class VideoPlayer:

    def __init__(self, paths):

        self.paths = paths
        self.N = len(paths)

        self.idx = 0
        self.playing = False  # Default paused

        # ⭐ separate toggles
        self.show_masks = True
        self.show_boxes = True

        self.last_time = time.perf_counter()
        self.fps = 0.0

        self.class_colors = {}  # cache

        # ORB toggles (Default Hidden)
        self.show_orb_accepted = False
        self.show_orb_rejected = False
        self.show_orb_mask = False

        #print("Loading ORB features (one time, may be slow)...")
        #self.orb_features = parse_features(ORB_FEATURE_FILE)
        print("Loading ORB compact cache...")
        data = np.load("data/results/orbslam3-slam-results/orb_features_compact.npz")

        self.orb_features = {
            int(k): data[k] for k in data.files
        }

        self.associate = parse_associate(ASSOCIATE_FILE)


        # --- guidance toggles (default ON) ---
        self.show_guidance_hand = True
        self.show_guidance_target = True

        # --- load jsonl guidance ---
        self.guidance = load_guidance_jsonl(GUIDANCE_JSONL)

        # expose current entry to GUI
        self.current_guidance = None

        # ----------------------------
        # NavMap images (exported)
        # ----------------------------
        self.navmap_paths = {}
        for p in NAVMAP_DIR.glob(NAVMAP_GLOB):
            try:
                fid = frame_id_from_stem(p.stem)   # parses 003360 from "nav_003360"
                self.navmap_paths[fid] = p
            except Exception:
                pass

        self._nav_placeholder = self._make_nav_placeholder(
            text="SLAM NavMap constructing",
            w=1024, h=768
        )

        self._last_nav_frame = self._nav_placeholder

        self.show_guidance_mask = False
        # ----------------------------
        # Guidance masks (per frame)
        # ----------------------------
        self.guidance_mask_paths = {}
        for p in GUIDANCE_MASK_DIR.glob(GUIDANCE_MASK_GLOB):
            try:
                fid = frame_id_from_stem(p.stem)   # mask_0000 -> 0
                self.guidance_mask_paths[fid] = p
            except Exception:
                pass


        cv2.namedWindow("Processed Frame", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Navmap", cv2.WINDOW_NORMAL)

        cv2.moveWindow("Processed Frame", 0, 0)
        cv2.moveWindow("Navmap", 700, 0)

    # --- friend-style MediaPipe skeleton connections ---
    _HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (9, 10), (10, 11), (11, 12),
        (13, 14), (14, 15), (15, 16),
        (0, 17), (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17),
    ]

    def _draw_hand_from_jsonl(self, frame, entry):
        lms = entry.get("hand_landmarks") or []
        if not lms:
            return frame

        h, w = frame.shape[:2]
        # id -> (x_px, y_px)
        pts = {}
        for lm in lms:
            try:
                idx = int(lm["id"])
                x = int(float(lm["x"]) * w)
                y = int(float(lm["y"]) * h)
                pts[idx] = (x, y)
            except Exception:
                pass

        # lines (yellow)
        for a, b in self._HAND_CONNECTIONS:
            if a in pts and b in pts:
                cv2.line(frame, pts[a], pts[b], (255, 255, 0), 2)

        # joints (red)
        for (x, y) in pts.values():
            cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)

        return frame

    def _draw_target_from_jsonl(self, frame, entry):
        task_loc = entry.get("task_loc") or {}
        px = task_loc.get("pixel", None)
        if not px:
            return frame

        try:
            x, y = int(px[0]), int(px[1])
        except Exception:
            return frame

        # cyan crosshair + ring
        cv2.circle(frame, (x, y), 12, (0, 255, 255), 3)
        cv2.line(frame, (x - 18, y), (x + 18, y), (0, 255, 255), 2)
        cv2.line(frame, (x, y - 18), (x, y + 18), (0, 255, 255), 2)

        # optional label near it (small, unobtrusive)
        label = entry.get("task", None)
        if label:
            cv2.putText(frame, str(label), (x + 14, y - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

        return frame

    # GlobNav 
    def _make_nav_placeholder(self, text: str, w: int, h: int):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # big centered text
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 1.2
        thickness = 3
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        x = (w - tw) // 2
        y = (h + th) // 2
        cv2.putText(img, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
        return img
    # Hand Mask
    def draw_guidance_mask_overlay(self, frame, stem):
        """
        Hard overlay (no blending).

        Supports:
        - grayscale mask
        - RGB mask
        - RGBA mask (uses alpha channel)
        """
        if not self.show_guidance_mask:
            return frame

        try:
            fid = frame_id_from_stem(stem)
        except Exception:
            return frame

        mask_path = self.guidance_mask_paths.get(fid, None)
        if mask_path is None or not mask_path.exists():
            return frame

        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            return frame

        # -------- grayscale --------
        if mask.ndim == 2:
            frame[mask > 0] = (255, 255, 255)

        # -------- RGB --------
        elif mask.shape[2] == 3:
            m = mask.sum(axis=2) > 0
            frame[m] = mask[m]

        # -------- RGBA (most likely your case) --------
        elif mask.shape[2] == 4:
            rgb = mask[:, :, :3]
            alpha = mask[:, :, 3] > 0
            frame[alpha] = rgb[alpha]

        return frame


    # =================================================
    # color helper
    # =================================================

    def get_color(self, cls):

        if cls not in self.class_colors:

            # golden ratio spacing (best distribution)
            hue = (cls * 0.61803398875) % 1.0

            r, g, b = colorsys.hsv_to_rgb(
                hue,
                0.85,   # high saturation
                0.95    # bright
            )

            self.class_colors[cls] = (
                int(r * 255),
                int(g * 255),
                int(b * 255),
            )

        return self.class_colors[cls]


    # =================================================
    # overlay
    # =================================================

    def draw_overlay(self, frame, stem):

        seg_file = SEGINFO_DIR / f"{stem}.npz"
        if not seg_file.exists():
            return frame

        data = np.load(seg_file, allow_pickle=True)

        masks = data["masks"]
        boxes = data["boxes"]
        classes = data["classes"]
        labels = data["labels"]

        overlay = frame.copy()

        for mask, box, cls, label in zip(masks, boxes, classes, labels):

            color = self.get_color(cls)

            x1, y1, x2, y2 = box.astype(int)

            # ---------- MASK ----------
            if self.show_masks:
                overlay[mask > 0] = color

            # ---------- BOX ----------
            if self.show_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                cv2.putText(
                    frame,
                    str(label),
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA
                )

        if self.show_masks:
            frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

        return frame

    # =================================================
    # ORB overlay  (ORDER-BASED, not filename-based)
    # =================================================

    def draw_orb_overlay(self, frame):

        # hold last valid frame
        if not hasattr(self, "_last_orb_pts"):
            self._last_orb_pts = None

        # ⭐ KEY POINT:
        # use playback index directly
        if self.idx in self.orb_features:
            self._last_orb_pts = self.orb_features[self.idx]

        pts = self._last_orb_pts
        if pts is None:
            return frame

        # ---------- mask ----------
        if self.show_orb_mask and self.idx < len(self.associate):
            _, mask_rel = self.associate[self.idx]
            mask = cv2.imread(str(DATASET_ROOT / mask_rel), 0)
            if mask is not None:
                overlay = frame.copy()
                overlay[mask == 255] = (0, 255, 255)
                frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

        # ---------- draw points ----------
        MAX_DRAW = 3000
        if len(pts) > MAX_DRAW:
            step = max(1, len(pts) // MAX_DRAW)
            pts = pts[::step]

        for p in pts:
            x = int(p["x"])
            y = int(p["y"])
            mpid = p["mpid"]
            s = 4

            if mpid >= 0:
                if not self.show_orb_accepted:
                    continue
                color = (0, 255, 0)
            else:
                if not self.show_orb_rejected:
                    continue
                color = (0, 0, 255)

            cv2.circle(frame, (x, y), 1, color, -1)
            cv2.rectangle(frame, (x - s, y - s), (x + s, y + s), color, 1)

        return frame


    # =================================================

    def update(self):

        start = time.perf_counter()

        if self.playing:

            path = self.paths[self.idx]

            original_frame = cv2.imread(str(path))
            processed_frame = original_frame.copy()   # ⭐ ALWAYS initialize

            # YOLO
            if self.show_masks or self.show_boxes:
                processed_frame = self.draw_overlay(processed_frame, path.stem)

            # ORB
            if self.show_orb_accepted or self.show_orb_rejected or self.show_orb_mask:
                processed_frame = self.draw_orb_overlay(processed_frame)

            # Mediapipe
            # Guidance mask (visual region)
            processed_frame = self.draw_guidance_mask_overlay(processed_frame, path.stem)

            # Mediapipe landmarks/target
            entry = self.guidance.get(self.idx, None)

            self.current_guidance = entry

            if entry is not None:
                if self.show_guidance_target:
                    processed_frame = self._draw_target_from_jsonl(processed_frame, entry)
                if self.show_guidance_hand:
                    processed_frame = self._draw_hand_from_jsonl(processed_frame, entry)
            else:
                self.current_guidance = None

            cv2.imshow("Processed Frame", processed_frame)

            # ----------------------------
            # NavMap display (by frame id)
            # ----------------------------
            fid = frame_id_from_stem(path.stem)  # IMPORTANT: use filename frame id, not self.idx
            nav_path = self.navmap_paths.get(fid, None)

            if nav_path is not None and nav_path.exists():
                nav_img = cv2.imread(str(nav_path))
                if nav_img is None:
                    nav_img = self._nav_placeholder
            else:
                nav_img = self._nav_placeholder

            self._last_nav_frame = nav_img  # keep last if you want
            cv2.imshow("Processed Frame", processed_frame)
            cv2.imshow("Navmap", nav_img)


            self.idx = (self.idx + 1) % self.N

        cv2.waitKey(1)

        dt = start - self.last_time
        if dt > 0:
            self.fps = 1.0 / dt
        self.last_time = start


# =====================================================
# Control panel
# =====================================================

class ControlPanel(ctk.CTk):

    def __init__(self, player, viewer):

        super().__init__()

        self.player = player
        self.viewer = viewer

        self.title("Navigation Control Panel")
        self.geometry("520x1000+40+40")

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.build_ui()
        self.loop()

    # -------------------------------------------------

    def open_viser(self):

        subprocess.Popen([
            "google-chrome",
            f"--app={VISER_URL}/?panel=collapsed",
            "--window-size=1200,900",
            "--window-position=1400,0",
            "--disable-infobars",
            "--no-first-run"
        ])

    # -------------------------------------------------

    def toggle_play(self):
        self.player.playing = not self.player.playing
        self.play_btn.configure(text="Pause" if self.player.playing else "Play")

    # -------------------------------------------------

    def slider_changed(self, value):
        self.player.idx = int(value)


    # =================================================
    # Visual helpers
    # =================================================

    def _state_color(self, state):
        return {
            "SEEKING":  "#9e9e9e",   # grey
            "GRASPING": "#ff9800",   # orange
            "HOLDING":  "#e53935",   # red
            "RELEASING":"#43a047",   # green
        }.get(state, "#607d8b")


    def _pretty_cmd(self, msg):
        """Convert text commands -> arrows (easier to see)."""
        if not msg:
            return "-"
        return (msg
                .replace("LEFT", "←")
                .replace("RIGHT", "→")
                .replace("UP", "↑")
                .replace("DOWN", "↓")
                .replace("FORWARD", "⇧"))

    # -------------------------------------------------

    def build_ui(self):

        # ==============================
        # Fonts (bigger everywhere)
        # ==============================
        FONT_TITLE   = ctk.CTkFont(size=28, weight="bold")   # was 24
        FONT_SECTION = ctk.CTkFont(size=23, weight="bold")   # was 20
        FONT_BODY    = ctk.CTkFont(size=19)                  # was 17
        FONT_BADGE   = ctk.CTkFont(size=26, weight="bold")   # was 20
        FONT_STATE   = ctk.CTkFont(size=38, weight="bold")   # was 32

        container = ctk.CTkFrame(self, corner_radius=15)
        container.pack(fill="both", expand=True, padx=22, pady=22)

        # =========================================================
        # PLAYBACK
        # =========================================================
        ctk.CTkLabel(container, text="Playback", font=FONT_TITLE)\
            .pack(anchor="w", pady=(0, 6))

        self.play_btn = ctk.CTkButton(
            container,
            text="Play",
            height=38,
            font=FONT_BODY,
            command=self.toggle_play
        )
        self.play_btn.pack(fill="x", pady=8)

        self.follow_switch = ctk.CTkSwitch(
            container, text="Follow Camera", font=FONT_BODY
        )
        self.follow_switch.select()
        self.follow_switch.pack(anchor="w", pady=6)


        # =========================================================
        # VISUALIZATION
        # =========================================================
        ctk.CTkLabel(container, text="Visualization", font=FONT_SECTION)\
            .pack(anchor="w", pady=(18, 4))

        yolo_mask_sw = ctk.CTkSwitch(
            container, text="Show Masks", font=FONT_BODY,
            command=lambda: setattr(self.player, "show_masks", yolo_mask_sw.get())
        )
        yolo_mask_sw.select()
        yolo_mask_sw.pack(anchor="w")

        box_sw = ctk.CTkSwitch(
            container, text="Show Boxes", font=FONT_BODY,
            command=lambda: setattr(self.player, "show_boxes", box_sw.get())
        )
        box_sw.select()
        box_sw.pack(anchor="w")


        # =========================================================
        # ORB
        # =========================================================
        ctk.CTkLabel(container, text="ORB Features", font=FONT_SECTION)\
            .pack(anchor="w", pady=(18, 4))

        acc_sw = ctk.CTkSwitch(
            container, text="Accepted", font=FONT_BODY,
            command=lambda: setattr(self.player, "show_orb_accepted", acc_sw.get())
        )
        acc_sw.pack(anchor="w")

        rej_sw = ctk.CTkSwitch(
            container, text="Rejected", font=FONT_BODY,
            command=lambda: setattr(self.player, "show_orb_rejected", rej_sw.get())
        )
        rej_sw.pack(anchor="w")

        orb_mask_sw = ctk.CTkSwitch(
            container, text="Mask", font=FONT_BODY,
            command=lambda: setattr(self.player, "show_orb_mask", orb_mask_sw.get())
        )
        orb_mask_sw.pack(anchor="w")


        # =========================================================
        # GUIDANCE SWITCHES
        # =========================================================
        ctk.CTkLabel(container, text="Guidance Overlay", font=FONT_SECTION)\
            .pack(anchor="w", pady=(18, 4))

        guid_target_sw = ctk.CTkSwitch(
            container, text="Target", font=FONT_BODY,
            command=lambda: setattr(self.player, "show_guidance_target", guid_target_sw.get())
        )
        guid_target_sw.select()
        guid_target_sw.pack(anchor="w")

        guid_hand_sw = ctk.CTkSwitch(
            container, text="Hand", font=FONT_BODY,
            command=lambda: setattr(self.player, "show_guidance_hand", guid_hand_sw.get())
        )
        guid_hand_sw.select()
        guid_hand_sw.pack(anchor="w")

        guid_mask_sw = ctk.CTkSwitch(
            container, text="Mask", font=FONT_BODY,
            command=lambda: setattr(self.player, "show_guidance_mask", guid_mask_sw.get())
        )
        guid_mask_sw.pack(anchor="w")


        # =========================================================
        # SLIDER + STATS
        # =========================================================
        self.slider = ctk.CTkSlider(
            container,
            from_=0,
            to=self.player.N - 1,
            height=18,
            command=self.slider_changed
        )
        self.slider.set(0)
        self.slider.pack(fill="x", pady=12)

        self.counter = ctk.CTkLabel(container, font=FONT_BODY)
        self.counter.pack()

        self.fps_label = ctk.CTkLabel(container, font=FONT_BODY)
        self.fps_label.pack()

        ctk.CTkButton(
            container,
            text="Open 3D Viewer (viser)",
            height=36,
            font=FONT_BODY,
            command=self.open_viser
        ).pack(fill="x", pady=18)


        # =========================================================
        # GUIDANCE STATE  (BIG BADGES ONLY — NO BOXES)
        # =========================================================
        ctk.CTkLabel(container, text="Guidance State", font=FONT_TITLE)\
            .pack(anchor="w", pady=(18, 8))


        # -------- BIG STATE BADGE --------
        self.state_badge = ctk.CTkLabel(
            container,
            text="SEEKING",
            font=FONT_STATE,
            height=64,
            corner_radius=22,
            fg_color="#3b3b3b",
            text_color="white"
        )
        self.state_badge.pack(fill="x", pady=(0, 12))


        # -------- badge helper --------
        def badge(text, color="#444444"):
            lbl = ctk.CTkLabel(
                container,
                text=text,
                font=FONT_BADGE,
                fg_color=color,
                corner_radius=16,
                padx=14,
                pady=7,
                anchor="w",
                text_color="white"
            )
            lbl.pack(fill="x", pady=4)
            return lbl


        # Individual info badges (NO background frame)
        self.task_lbl  = badge("Task: -")
        self.guide_lbl = badge("Guide: -")
        self.lock_lbl  = badge("Lock: -")
        self.palm_lbl  = badge("Palm: -")

        self._last_state = None




    # -------------------------------------------------
    def loop(self):

        self.player.update()

        self.slider.set(self.player.idx)

        follow = self.player.playing and self.follow_switch.get()
        self.viewer.set_frame(self.player.idx, follow_camera=follow)

        self.counter.configure(text=f"Frame: {self.player.idx+1}/{self.player.N}")
        self.fps_label.configure(text=f"FPS: {self.player.fps:5.1f}")

        # =================================================
        # ⭐ Guidance GUI (big + impossible to ignore)
        # =================================================

        e = self.player.current_guidance

        if e is None:
            self.state_badge.configure(text="—", fg_color="#333333")

            self.task_lbl.configure(text="Task: -")
            self.guide_lbl.configure(text="Guide: -")
            self.lock_lbl.configure(text="Lock: -")
            self.palm_lbl.configure(text="Palm open: -")

        else:
            state = e.get("state", "-")

            # BIG colored badge
            self.state_badge.configure(
                text=f"   {state}   ",
                fg_color=self._state_color(state)
            )

            # blink on state change (very noticeable)
            if state != self._last_state:
                self.state_badge.configure(text_color="black")
                self.after(120, lambda: self.state_badge.configure(text_color="white"))
                self._last_state = state

            self.task_lbl.configure(text=f"Task: {e.get('task', '-')}")
            self.guide_lbl.configure(
                text=f"Guide: {self._pretty_cmd(e.get('guide_msg',''))}"
            )
            self.lock_lbl.configure(text=f"Lock: {e.get('lock_label', '-')}")
            self.palm_lbl.configure(text=f"Palm open: {bool(e.get('palm_open', False))}")

        self.after(int(1000/FPS_TARGET), self.loop)




# =====================================================
# run
# =====================================================

if __name__ == "__main__":

    paths = sorted(IMAGE_DIR.glob("*"))

    player = VideoPlayer(paths)
    viewer = ViserViewer()

    app = ControlPanel(player, viewer)
    app.mainloop()