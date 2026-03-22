from pathlib import Path
import cv2
import numpy as np


MASK_DIR = Path("mask")
OUT_DIR = Path("masks")

KERNEL_SIZE = 10
ITERATIONS = 1


def dilate_masks(folder: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)

    kernel = np.ones((KERNEL_SIZE, KERNEL_SIZE), np.uint8)

    for p in folder.glob("*.png"):   # masks usually png only
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)

        if img is None:
            print(f"⚠️ Skipping unreadable file: {p.name}")
            continue

        # enforce clean binary mask (0 / 255)
        _, mask = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

        dilated = cv2.dilate(mask, kernel, iterations=ITERATIONS)

        out_path = out / p.name
        cv2.imwrite(str(out_path), dilated)

        print(f"✓ {p.name}")

    print(f"\nDone. Output written to: {out.resolve()}")


if __name__ == "__main__":
    if not MASK_DIR.exists():
        raise SystemExit(f"Folder '{MASK_DIR}' not found.")

    dilate_masks(MASK_DIR, OUT_DIR)
