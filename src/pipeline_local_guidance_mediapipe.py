import cv2
from pathlib import Path
import mediapipe as mp
import numpy as np
import os
from collections import deque, defaultdict
from ultralytics import YOLO
import json

# ================= Config =================
ROOT = Path(__file__).resolve().parents[1]

INPUT_BASE = ROOT / "data/raw/final-recording-dataset-run2-2"
OUTPUT_BASE = ROOT / "data/results/orbslam3-masked-dataset"

RGB_FOLDER = INPUT_BASE / "rgb"     
DEPTH_FOLDER = INPUT_BASE / "depth"

OUTPUT_BASE = ROOT / "data/results/mediapipe-local-guidance"
OUTPUT_VIDEO_PATH = OUTPUT_BASE / 'FINAL.mp4'
MASK_FOLDER = OUTPUT_BASE / 'masks'

YOLO_MODEL_PATH = ROOT / "model/ultralytics-yolo-trained/weights/last.pt"
MP_MODEL_PATH = ROOT /'model/mediapipe-hand-landmarker/hand_landmarker.task'
DATA_OUTPUT_PATH = OUTPUT_BASE / 'local_output.json'

# Camera parameters
FPS = 20
CAMERA_INTRINSICS = {
    'fx': 607.7611694335938, 'fy': 606.5545043945312,
    'cx': 328.2562561035156, 'cy': 237.27389526367188,
    'scale': 0.001 
}

# Logic parameters
HAND_YOLO_IDS = [6, 7] 
CONF_THRESHOLD = 0.5   
GRASP_DIST_THRESH = 0.18 
GRASP_DIST_THRESH_LONG = 0.30 
HOLD_TIME_THRESH = 3.0   
RELEASE_DIST_THRESH = 0.22 
RELEASE_DIST_THRESH_LONG = 0.4 
LONG_OBJECT_LABELS = ['spoon-big']

# ================= Tools =================

class GeometryUtils:
    # Geometry utility functions
    @staticmethod
    def deproject_pixel_to_point(u, v, depth_val, intrinsics):
        # Pixel to 3D point
        if depth_val <= 0: return None
        z = float(depth_val) * intrinsics['scale']
        x = (u - intrinsics['cx']) * z / intrinsics['fx']
        y = (v - intrinsics['cy']) * z / intrinsics['fy']
        return np.array([x, y, z])

    @staticmethod
    def process_mask_data(mask_raw, img_shape, depth_frame):
        # keypoint and depth from mask
        h, w = img_shape[:2]
        mask_resized = cv2.resize(np.array(mask_raw), (w, h), interpolation=cv2.INTER_NEAREST)
        binary_mask = (mask_resized > 0.5).astype(np.uint8)

        M = cv2.moments(binary_mask)
        if M["m00"] == 0: return None, None, None 
        
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        if depth_frame.shape[:2] != (h, w): return None, None, None
            
        roi_depth = depth_frame[binary_mask == 1]
        valid_depths = roi_depth[roi_depth > 0] 
        
        if len(valid_depths) == 0: depth_median = 0
        else: depth_median = np.median(valid_depths)

        return (cx, cy), depth_median, binary_mask

    @staticmethod
    def get_stove_union_box(objects):
        # Get union box of all stove-area objects
        stove_boxes = [obj['box'] for obj in objects if obj['label'] == 'stove-area']
        if not stove_boxes:
            return None
        
        x1s = [b[0] for b in stove_boxes]
        y1s = [b[1] for b in stove_boxes]
        x2s = [b[2] for b in stove_boxes]
        y2s = [b[3] for b in stove_boxes]
        
        return (min(x1s), min(y1s), max(x2s), max(y2s))

# ================= Hand Gestures =================

class HandObjectDetector:
    def __init__(self):
        base_options = mp.tasks.BaseOptions(model_asset_path=str(MP_MODEL_PATH))
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2
        )
        self.mp_landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.yolo_model = YOLO(YOLO_MODEL_PATH)

    def _is_palm_open(self, landmarks, w, h):
        # Threshold-based palm open detection
        wrist = landmarks[0]
        middle_mcp = landmarks[9]
        palm_len = np.hypot(middle_mcp.x - wrist.x, middle_mcp.y - wrist.y)
        if palm_len == 0: return False

        tip_indices = [8, 12, 16, 20]
        ratios = []
        for idx in tip_indices:
            tip = landmarks[idx]
            tip_dist = np.hypot(tip.x - wrist.x, tip.y - wrist.y)
            ratios.append(tip_dist / palm_len)
        return np.mean(ratios) > 1.65

    def process(self, rgb_img, depth_img, timestamp_ms, locking_target=None):
        h, w = rgb_img.shape[:2]
        
        # --- YOLO ---
        yolo_results = self.yolo_model.predict(rgb_img, conf=CONF_THRESHOLD, save=False, verbose=False)[0]
        yolo_annotated_img = yolo_results.plot() 

        objects = []
        yolo_hand_candidates = []
        obj_candidates = {} 

        if yolo_results.masks is not None:
            masks_data = yolo_results.masks.data.cpu().numpy()
            boxes = yolo_results.boxes
            
            for i, mask_raw in enumerate(masks_data):
                cls_id = int(boxes.cls[i])
                centroid_px, depth_val, _ = GeometryUtils.process_mask_data(mask_raw, (h, w), depth_img)
                
                if centroid_px is None or depth_val <= 0: continue
                
                pos_3d = GeometryUtils.deproject_pixel_to_point(
                    centroid_px[0], centroid_px[1], depth_val, CAMERA_INTRINSICS
                )
                if pos_3d is None: continue

                label_name = self.yolo_model.names[cls_id]
                box_coord = boxes.xyxy[i].cpu().numpy()

                item = {
                    'label': label_name,
                    'pos_3d': pos_3d,
                    'pixel': centroid_px,
                    'depth': depth_val,
                    'box': box_coord, 
                    'is_long': label_name in LONG_OBJECT_LABELS
                }

                if cls_id in HAND_YOLO_IDS:
                    yolo_hand_candidates.append(item)
                else:
                    label = item['label']
                    if label not in obj_candidates: obj_candidates[label] = []
                    obj_candidates[label].append(item)

        # Filter objects based on locking_target(excluding hands and stove-area)
        for label, items in obj_candidates.items():
            if label == 'stove-area':
                objects.extend(items) 
            elif len(items) == 1:
                objects.append(items[0])
            else:
                # Top-Most strategy
                best_item = min(items, key=lambda x: x['pixel'][1])
                objects.append(best_item)

        # --- MediaPipe ---
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
        mp_result = self.mp_landmarker.detect_for_video(mp_image, timestamp_ms)

        # --- Merge ---
        final_hand_3d = None
        final_hand_px = None 
        is_palm_open = False 
        
        mp_hand_3d, mp_hand_px = self._get_mp_centroid(mp_result, w, h, depth_img)
        
        if mp_hand_3d is not None:
            final_hand_3d = mp_hand_3d
            final_hand_px = mp_hand_px
            if mp_result.hand_landmarks:
                is_palm_open = self._is_palm_open(mp_result.hand_landmarks[0], w, h)
                
        elif len(yolo_hand_candidates) > 0:
            best_yolo_hand = min(yolo_hand_candidates, key=lambda x: x['pos_3d'][2])
            final_hand_3d = best_yolo_hand['pos_3d']
            final_hand_px = best_yolo_hand['pixel'] 

        return final_hand_3d, final_hand_px, objects, (mp_result, yolo_annotated_img), is_palm_open

    def _get_mp_centroid(self, mp_result, w, h, depth_img):
        # Get closest hand centroid from MediaPipe results
        if not mp_result.hand_landmarks: return None, None
        
        closest_hand_3d = None
        closest_hand_px = None
        min_z = float('inf')

        for landmarks in mp_result.hand_landmarks:
            PALM_INDICES = [0, 5, 9, 13, 17]
            valid_points = []
            valid_pixels = []
            
            for idx in PALM_INDICES:
                p = landmarks[idx]
                px, py = int(p.x * w), int(p.y * h)
                if 0 <= px < w and 0 <= py < h:
                    d = depth_img[py, px]
                    coords = GeometryUtils.deproject_pixel_to_point(px, py, d, CAMERA_INTRINSICS)
                    if coords is not None: 
                        valid_points.append(coords)
                        valid_pixels.append([px, py])
            
            if valid_points:
                current_centroid_3d = np.mean(valid_points, axis=0)
                current_z = current_centroid_3d[2]
                if current_z < min_z:
                    min_z = current_z
                    closest_hand_3d = current_centroid_3d
                    closest_hand_px = np.mean(valid_pixels, axis=0).astype(int)
        
        return closest_hand_3d, closest_hand_px

# ================= State Machine =================

class StateMachine:
    # State: SEEKING, GRASPING, HOLDING, RELEASING
    def __init__(self):
        self.state = "SEEKING"
        self.target_obj = None
        #self.target_name = None
        self.timer = 0
        self.fps = FPS
        self.stable_counter = 0
        # --- Lost Hand Timer ---
        self.lost_hand_timer = 0 
        self.LOST_THRESHOLD =  1 * self.fps # 1秒超时 (20帧)

    def update(self, hand_3d, objects, is_palm_open=False):
        # --- Watchdog Logic ---
        if hand_3d is None:
            self.lost_hand_timer += 1
            if self.lost_hand_timer > self.LOST_THRESHOLD:
                if self.state != "SEEKING":
                    print(">>> [Watchdog] Hand lost for too long, resetting to SEEKING.")
                
                # If holding, switch to RELEASING; else SEEKING
                if self.state == "HOLDING":
                    self.state = "RELEASING"
                    self.lost_hand_timer = 0
                    
                else:
                    self.state = "SEEKING"
                    self.target_obj = None
                    self.timer = 0
                    self.stable_counter = 0

            return self.state, self.target_obj, float('inf')
        else:
            self.lost_hand_timer = 0
        
        # --- Find Closest Object ---
        min_dist = float('inf')
        closest_obj = None
        current_thresh = GRASP_DIST_THRESH
        current_release_thresh = RELEASE_DIST_THRESH
        turn_grasp = 5
        turn_hold = HOLD_TIME_THRESH


        for obj in objects:
            d = np.linalg.norm(hand_3d - obj['pos_3d'])
            if d < min_dist:
                min_dist = d
                closest_obj = obj
                if obj.get('is_long', False):
                    current_thresh = GRASP_DIST_THRESH_LONG
                    current_release_thresh = RELEASE_DIST_THRESH_LONG
                    turn_grasp = 25
                    turn_hold = HOLD_TIME_THRESH + 5
                else:
                    current_thresh = GRASP_DIST_THRESH
                    current_release_thresh = RELEASE_DIST_THRESH
                    turn_grasp = 5
                    turn_hold = HOLD_TIME_THRESH
        # --- State Machine Logic ---
        if self.state == "SEEKING":
            # Only consider grasping if hand is not open
            if closest_obj and min_dist < current_thresh and not is_palm_open:
                self.stable_counter += 1
                if self.stable_counter > turn_grasp:
                    self.state = "GRASPING"
                    self.target_obj = closest_obj
                    self.timer = 0
                    self.stable_counter = 0
                    print(f">>> Grasping")
            else:
                self.stable_counter = 0

        elif self.state == "GRASPING":
            if is_palm_open:
                # 如果手掌张开，立即放弃抓取，回到 SEEKING
                self.state = "SEEKING"
                self.target_obj = None
                self.timer = 0
                self.stable_counter = 0
                print(f">>> Palm opened, aborting GRASPING.")
                return self.state, self.target_obj, min_dist
            self.timer += 1
            if self.timer > turn_hold* self.fps:
                self.state = "HOLDING"
                print(f">>> Holding")
                self.target_obj = closest_obj
                #self.target_name = self.target_obj['label'] if self.target_obj else None

        elif self.state == "HOLDING":
            if min_dist > current_release_thresh:
                self.stable_counter += 1
                # After 6 frames of being far away, release
                if self.stable_counter > 6:
                    self.state = "RELEASING"
                    self.timer = 0
                    self.stable_counter = 0
                    #self.target_name = None
                    print(f">>> Releasing")
            else:
                self.stable_counter = 0

        elif self.state == "RELEASING":
            self.timer += 1
            if self.timer > 1.0 * self.fps: 
                self.state = "SEEKING"
                self.target_obj = None
                self.stable_counter = 0

        return self.state, self.target_obj, min_dist

# ================= Navigation Assistant =================

class TaskNavigator:
    def __init__(self):
        self.task_list = ["pot", "canned-tomato-1", "pasta", "salt", "canned-tomato-2", "spoon-big", "ALL DONE"]
        self.task_idx = 0
        self.prev_state = "SEEKING"
        self.nav_message = ""
        self.last_stove_box = None     
        self.place_success_buffer = 0  
        self.BUFFER_FRAMES = 20        

    def update(self, state, hand_px, hand_depth, objects, target_obj_from_machine):
        current_px = None
        current_z = None

        if hand_px is not None and hand_depth > 0.8:
            hand_px = None
        
        self.nav_message = ""
        
        # Stove box
        current_stove_box = GeometryUtils.get_stove_union_box(objects)
        if current_stove_box:
            self.last_stove_box = current_stove_box 
        
        active_stove_box = current_stove_box if current_stove_box else self.last_stove_box

        # 2. Placement Determination
        if state in ["GRASPING", "HOLDING"] and active_stove_box:
            current_target_name = self.task_list[self.task_idx]
            candidates = [obj for obj in objects if obj['label'] == current_target_name]
            check_px = None
            if candidates:
                # If YOLO sees the object
                target = min(candidates, key=lambda o: o['pixel'][1])
                check_px = target['pixel']
                current_px = check_px
                current_z = target['depth'] * 0.001
            
            elif hand_px is not None:
                # IF YOLO does not see the object, use hand position
                check_px = hand_px
                current_px = hand_px
                current_z = hand_depth
            
            if check_px is not None:
                tx, ty = check_px
                sx1, sy1, sx2, sy2 = active_stove_box
                
                # If the target is within the stove box
                if sx1 < tx < sx2 and sy1 < ty < sy2:
                    self.place_success_buffer = self.BUFFER_FRAMES 
                    self.nav_message = "PLACE HERE"
        
        if self.place_success_buffer > 0:
            self.place_success_buffer -= 1

        # Task Completion Check
        if self.prev_state == "HOLDING" and state != "HOLDING":
            if self.place_success_buffer > 0:
                print(f">>> [Guide] Task completed: {self.task_list[self.task_idx]}")
                self.task_idx = (self.task_idx + 1) % len(self.task_list) 
                self.place_success_buffer = 0 
            else:
                print(f">>> [Guide] Placement failed/interrupted: {self.task_list[self.task_idx]}")
        
        self.prev_state = state
        
        # Navigation Instructions, only in SEEKING state
        if state == "SEEKING" and hand_px is not None:
            current_target_name = self.task_list[self.task_idx]
            
            candidates = [obj for obj in objects if obj['label'] == current_target_name]
            if not candidates:
                self.nav_message = None #f"Searching {current_target_name}..."
            else:
                target = min(candidates, key=lambda o: o['pixel'][1])
                tx, ty = target['pixel']
                hx, hy = hand_px
                
                current_px = target['pixel']
                current_z = target['depth'] * 0.001

                cmds = []
                dead_zone = 50 
                
                if tx < hx - dead_zone: cmds.append("LEFT")
                elif tx > hx + dead_zone: cmds.append("RIGHT")
                
                if ty < hy - dead_zone - 30: cmds.append("UP")
                elif ty > hy + dead_zone: cmds.append("DOWN")

                target_z_m = target['depth'] * 0.001
                if target_z_m > hand_depth + 0.20:
                     cmds.append("FORWARD")
                
                if cmds:
                    self.nav_message = " ".join(cmds)
                else:
                    self.nav_message = "GRASP IT"

        return self.nav_message, self.task_list[self.task_idx], current_px, current_z

# ================= Visualization =================

def draw_ui(yolo_plot_img, hand_3d, objects, state, target_obj, mp_result, is_palm_open, nav_info):
    overlay = yolo_plot_img.copy() 
    h, w = overlay.shape[:2]
    nav_msg, task_name, current_px, current_z = nav_info

    # Hand Landmarks
    if mp_result.hand_landmarks:
        HAND_CONNECTIONS = [
            (0, 1), (1, 2), (2, 3), (3, 4),      
            (0, 5), (5, 6), (6, 7), (7, 8),      
            (9, 10), (10, 11), (11, 12),         
            (13, 14), (14, 15), (15, 16),        
            (0, 17), (17, 18), (18, 19), (19, 20), 
            (5, 9), (9, 13), (13, 17)            
        ]
        for landmarks in mp_result.hand_landmarks:
            for conn in HAND_CONNECTIONS:
                p1, p2 = landmarks[conn[0]], landmarks[conn[1]]
                pt1 = (int(p1.x * w), int(p1.y * h))
                pt2 = (int(p2.x * w), int(p2.y * h))
                cv2.line(overlay, pt1, pt2, (255, 255, 0), 2)
            for p in landmarks:
                cx, cy = int(p.x * w), int(p.y * h)
                cv2.circle(overlay, (cx, cy), 3, (0, 0, 255), -1)

    # Status Texts
    text = f"Palm Open: {is_palm_open}"
    # Status Panel
    panel_w = 320
    cv2.rectangle(overlay, (0, 0), (panel_w, 110), (2,2,2), -1)
    
    state_color = {
        "SEEKING": (200, 200, 200), "GRASPING": (0, 165, 255),
        "HOLDING": (0, 0, 255), "RELEASING": (0, 255, 0)
    }.get(state, (255, 255, 255))

    cv2.putText(overlay, f"STATE: {state}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, state_color, 2)
    
    obj_str = target_obj['label'] if target_obj else "None"
    
    if target_obj is not None:
        x1, y1, x2, y2 = target_obj['box'].astype(int)
        highlight_color = (0, 255, 255) 
        thickness = 4
        cv2.rectangle(overlay, (x1, y1), (x2, y2), highlight_color, thickness)
        label_text = f"TARGET: {obj_str}"
        (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(overlay, (x1, y1 - 25), (x1 + text_w + 10, y1), highlight_color, -1)
        cv2.putText(overlay, label_text, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    # Navigation Info
    cv2.putText(overlay, f"Task: {task_name}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(overlay, f"Guide: {nav_msg}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Placement Hint
    '''
    if place_msg:
        cv2.putText(overlay, place_msg, (w//2 - 150, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)
    '''
    return cv2.addWeighted(overlay, 0.8, yolo_plot_img, 0.2, 0)

def numpy_type_handler(obj):
    # JSON serializer for numpy types
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

# ================= Main Program =================

def main():
    detector = HandObjectDetector()
    machine = StateMachine()
    navigator = TaskNavigator()

    # -------------------------------------------------
    # Ensure output directories exist (correct paths)
    # -------------------------------------------------
    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    MASK_FOLDER.mkdir(parents=True, exist_ok=True)

    rgb_files = [f for f in os.listdir(RGB_FOLDER) if f.endswith(".jpg")]

    try:
        rgb_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))
    except Exception:
        rgb_files.sort()

    print(f"Start process {len(rgb_files)} frames...")

    # -------------------------------------------------
    # Initialize video writer
    # -------------------------------------------------
    first_path = RGB_FOLDER / rgb_files[0]
    first = cv2.imread(str(first_path))
    if first is None:
        print("Cannot read the first RGB image.")
        return

    h, w = first.shape[:2]

    out = cv2.VideoWriter(
        str(OUTPUT_VIDEO_PATH),
        cv2.VideoWriter_fourcc(*'mp4v'),
        FPS,
        (w, h),
    )

    data_log_path = DATA_OUTPUT_PATH.with_suffix(".jsonl")
    data_log_file = open(data_log_path, "w", encoding="utf-8")

    # -------------------------------------------------
    # Frame loop
    # -------------------------------------------------
    for i, rgb_name in enumerate(rgb_files):

        if i % 20 == 0:
            print(f"Processing {i / 20:.1f} seconds")

        # ---------- filenames ----------
        try:
            file_id_str = rgb_name.split('_')[1].split('.')[0]
            mask_filename = f"mask_{file_id_str}.png"
        except Exception:
            file_id_str = str(i)
            mask_filename = f"mask_{i:04d}.png"

        rgb_path = RGB_FOLDER / rgb_name
        depth_name = rgb_name.replace("color", "depth").replace(".jpg", ".png")
        depth_path = DEPTH_FOLDER / depth_name

        mask_path = MASK_FOLDER / mask_filename

        def save_empty_mask():
            empty_mask = np.zeros((h, w, 4), dtype=np.uint8)
            cv2.imwrite(str(mask_path), empty_mask)

        # ---------- load images ----------
        img_bgr = cv2.imread(str(rgb_path))
        if img_bgr is None:
            save_empty_mask()
            continue

        depth_img = None
        if depth_path.exists():
            depth_img = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)

        if depth_img is None:
            save_empty_mask()
            continue

        # ---------- preprocessing ----------
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        img_enhanced = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

        # ---------- detection ----------
        timestamp = int(i * (1000 / FPS))
        hand_3d, hand_px, objects, (mp_result, yolo_plot), is_palm_open = detector.process(
            img_enhanced, depth_img, timestamp
        )

        state, stale_target_obj, min_dist = machine.update(hand_3d, objects, is_palm_open)

        # refresh target
        fresh_target_obj = None
        if stale_target_obj:
            candidates = [o for o in objects if o["label"] == stale_target_obj["label"]]
            fresh_target_obj = (
                min(candidates, key=lambda o: o["pixel"][1])
                if candidates else stale_target_obj
            )

        hand_depth = hand_3d[2] if hand_3d is not None else 0.0
        nav_info = navigator.update(state, hand_px, hand_depth, objects, fresh_target_obj)

        # ---------- logging ----------
        task_loc = {
            "pixel": nav_info[2] if nav_info[2] is not None else None,
            "depth": float(nav_info[3]) if nav_info[3] is not None else None,
        }

        hand_landmarks_data = []
        if mp_result.hand_landmarks:
            for idx, lm in enumerate(mp_result.hand_landmarks[0]):
                hand_landmarks_data.append(
                    {"id": idx, "x": lm.x, "y": lm.y, "z": lm.z}
                )

        frame_data = {
            "frame_id": int(file_id_str) if file_id_str.isdigit() else i,
            "task": nav_info[1],
            "state": state,
            "guide_msg": nav_info[0],
            "lock_label": fresh_target_obj["label"] if fresh_target_obj else None,
            "palm_open": bool(is_palm_open),
            "hand_landmarks": hand_landmarks_data,
            "hand_px": list(hand_px) if hand_px is not None else None,
            "hand_3d": hand_3d.tolist() if hand_3d is not None else None,
            "task_loc": task_loc,
            "nearest_obj_dist": float(min_dist)
            if (min_dist not in [None, float("inf")]) else None,
        }

        data_log_file.write(
            json.dumps(frame_data, ensure_ascii=False, default=numpy_type_handler) + "\n"
        )

        # ---------- visualization ----------
        final_frame = draw_ui(
            yolo_plot, hand_3d, objects, state, fresh_target_obj,
            mp_result, is_palm_open, nav_info
        )

        out.write(final_frame)
        cv2.imshow("System", final_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        # ---------- mask ----------
        mask_canvas = np.zeros_like(img_enhanced)

        for obj in objects:
            x1, y1, x2, y2 = obj["box"].astype(int)
            cv2.rectangle(mask_canvas, (x1, y1), (x2, y2), (225, 105, 65), 2)
            cv2.putText(mask_canvas, obj["label"], (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (225, 105, 65), 1)

        final_mask_bgr = draw_ui(
            mask_canvas, hand_3d, objects, state, fresh_target_obj,
            mp_result, is_palm_open, nav_info
        )

        final_mask_rgba = cv2.cvtColor(final_mask_bgr, cv2.COLOR_BGR2BGRA)
        gray = cv2.cvtColor(final_mask_bgr, cv2.COLOR_BGR2GRAY)
        _, alpha = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        final_mask_rgba[:, :, 3] = alpha

        cv2.imwrite(str(mask_path), final_mask_rgba)

    # -------------------------------------------------
    # cleanup
    # -------------------------------------------------
    data_log_file.close()
    out.release()
    cv2.destroyAllWindows()

    print(f"Done! Log saved to {data_log_path}")


if __name__ == "__main__":
    main()
