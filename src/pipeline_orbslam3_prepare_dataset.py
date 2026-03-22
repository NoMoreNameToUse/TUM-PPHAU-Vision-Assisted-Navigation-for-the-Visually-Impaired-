from pathlib import Path
import shutil
import cv2
import numpy as np
import re

# --------------------------------------------------
# Repo root
# --------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

INPUT_BASE = ROOT / "data/raw/final-recording-dataset-run2-2"
MASK_IN = ROOT / "data/results/yolo-inference-result/masks"

OUTPUT_BASE = ROOT / "data/results/orbslam3-masked-dataset"

RGB_IN = INPUT_BASE / "rgb"
DEPTH_IN = INPUT_BASE / "depth"

RGB_OUT = OUTPUT_BASE / "rgb"
DEPTH_OUT = OUTPUT_BASE / "depth"
MASK_OUT = OUTPUT_BASE / "masks"

CAMERA_SRC = ROOT / "assets/camera.yaml"
CAMERA_DST = OUTPUT_BASE / "camera.yaml"

# --------------------------------------------------
# Copy helpers
# --------------------------------------------------
def copy_folder(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)

    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in exts)

    for i, f in enumerate(files):
        shutil.copy2(f, dst / f.name)
        print(f"[{i+1}/{len(files)}] copied {f.name}")


# --------------------------------------------------
# Mask dilation
# --------------------------------------------------
KERNEL_SIZE = 10
ITERATIONS = 1


def dilate_masks(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)

    kernel = np.ones((KERNEL_SIZE, KERNEL_SIZE), np.uint8)
    files = sorted(src.glob("*.png"))

    for i, p in enumerate(files):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)

        if img is None:
            print(f"⚠️  skipping unreadable: {p.name}")
            continue

        _, mask = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
        dilated = cv2.dilate(mask, kernel, iterations=ITERATIONS)

        cv2.imwrite(str(dst / p.name), dilated)
        print(f"[{i+1}/{len(files)}] dilated {p.name}")

def extract_index(path: Path):
    """
    Extract numeric index from:
      color_0007.jpg
      depth_0007.png
      color_0007_mask.png
    """
    m = re.search(r'_(\d+)', path.stem)
    return int(m.group(1)) if m else None


def generate_associate(dataset_root: Path, fps: float):
    """
    Create associate.txt inside dataset_root
    """
    rgb_dir = dataset_root / "rgb"
    depth_dir = dataset_root / "depth"
    mask_dir = dataset_root / "masks"

    rgb_files = sorted(rgb_dir.glob("*.jpg")) + sorted(rgb_dir.glob("*.png"))
    depth_files = sorted(depth_dir.glob("*.png"))
    mask_files = sorted(mask_dir.glob("*.png"))

    if not rgb_files or not depth_files or not mask_files:
        raise RuntimeError("Missing rgb/depth/mask images for association")

    rgb_map = {extract_index(p): p for p in rgb_files if extract_index(p) is not None}
    depth_map = {extract_index(p): p for p in depth_files if extract_index(p) is not None}
    mask_map = {extract_index(p): p for p in mask_files if extract_index(p) is not None}

    common = sorted(set(rgb_map) & set(depth_map) & set(mask_map))

    print(f"RGB: {len(rgb_map)} | Depth: {len(depth_map)} | Mask: {len(mask_map)}")
    print(f"Matched: {len(common)}")

    if not common:
        raise RuntimeError("No matching frame indices found")

    dt = 1.0 / fps
    out_file = dataset_root / "associate.txt"

    with open(out_file, "w") as f:
        for i, idx in enumerate(common):
            t = i * dt

            rgb_rel = rgb_map[idx].relative_to(dataset_root)
            depth_rel = depth_map[idx].relative_to(dataset_root)
            mask_rel = mask_map[idx].relative_to(dataset_root)

            f.write(
                f"{t:.6f} {rgb_rel} "
                f"{t:.6f} {depth_rel} "
                f"{mask_rel}\n"
            )


    print(f"✔ associate.txt written to {out_file}")


def copy_camera_file(src: Path, dst: Path):
    if not src.exists():
        raise FileNotFoundError(f"Camera file not found: {src}")

    shutil.copy2(src, dst)
    print(f"✔ copied camera.yaml → {dst}")


# --------------------------------------------------
# Main pipeline
# --------------------------------------------------
def main():
    print("Copying RGB...")
    copy_folder(RGB_IN, RGB_OUT)

    print("Copying depth...")
    copy_folder(DEPTH_IN, DEPTH_OUT)

    print("Dilating masks...")
    dilate_masks(MASK_IN, MASK_OUT)

    print("Generating associate.txt...")
    generate_associate(OUTPUT_BASE, fps=20)

    print("Copying camera config...")
    copy_camera_file(CAMERA_SRC, CAMERA_DST)

    print("\n✔ ORB-SLAM dataset prepared!")

if __name__ == "__main__":
    main()
