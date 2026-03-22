import shutil
from pathlib import Path
import re

# ---------- CONFIG ----------
base_fps = 20
fps = 0.25
input_root = Path(".")
depth_dir = input_root / "depth"
rgb_dir = input_root / "rgb"
output_root = Path(f"output_{fps}fps")

step = base_fps / fps
# ----------------------------

out_depth = output_root / "depth"
out_rgb = output_root / "rgb"
out_depth.mkdir(parents=True, exist_ok=True)
out_rgb.mkdir(parents=True, exist_ok=True)

def index_from_name(path):
    m = re.search(r"_(\d+)\.", path.name)
    return int(m.group(1)) if m else None

# Build index → file maps
depth_map = {index_from_name(p): p for p in depth_dir.glob("depth_*.png")}
rgb_map   = {index_from_name(p): p for p in rgb_dir.glob("color_*.jpg")}

# Remove invalid keys
depth_map = {k: v for k, v in depth_map.items() if k is not None}
rgb_map   = {k: v for k, v in rgb_map.items() if k is not None}

# Use only synchronized frames
common_indices = sorted(set(depth_map) & set(rgb_map))

kept = 0
for idx in common_indices:
    if idx % step != 0:
        continue

    shutil.copy(depth_map[idx], out_depth / depth_map[idx].name)
    shutil.copy(rgb_map[idx], out_rgb / rgb_map[idx].name)
    kept += 1

print(f"Kept {kept} synchronized frame pairs at {fps} fps")
print(f"Output written to '{output_root}/'")

