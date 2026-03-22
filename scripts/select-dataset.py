import shutil
from pathlib import Path

# ========= CONFIG =========
START = 3400
END = 4200  # inclusive

SRC_DEPTH = Path("depth")
SRC_RGB = Path("rgb")
SRC_MASKS = Path("masks")

DST_ROOT = Path("dataset_selected")
# ==========================


def copy_range(src_dir: Path, dst_dir: Path, name_func):
    dst_dir.mkdir(parents=True, exist_ok=True)

    for i in range(START, END + 1):
        name = name_func(i)
        src_file = src_dir / name
        dst_file = dst_dir / name

        if src_file.exists():
            shutil.copy2(src_file, dst_file)
        else:
            print(f"⚠ Missing: {src_file}")


def main():
    print(f"Copying frames {START}–{END} ...")

    # depth/depth_00000.png
    copy_range(
        SRC_DEPTH,
        DST_ROOT / "depth",
        lambda i: f"depth_{i:05d}.png"
    )

    # rgb/color_00000.jpg
    copy_range(
        SRC_RGB,
        DST_ROOT / "rgb",
        lambda i: f"color_{i:05d}.jpg"
    )

    # masks/color_00000_mask.png
    copy_range(
        SRC_MASKS,
        DST_ROOT / "masks",
        lambda i: f"color_{i:05d}_mask.png"
    )

    print("Done ✔")


if __name__ == "__main__":
    main()

