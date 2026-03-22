#!/usr/bin/env python3
"""
Generate associate.txt for ORB-SLAM3 from:

  ./rgb/color_XXXX.jpg
  ./depth/depth_XXXX.png

Usage:
  python3 make_associate.py --fps 2.5

The file associate.txt is written to the current directory.
"""

import argparse
import glob
import os
import re
import sys


def extract_index(path):
    """
    Extract numeric frame index from filenames like:
      color_0007.jpg
      depth_0123.png
    """
    m = re.search(r'_(\d+)\.(jpg|png)$', os.path.basename(path))
    return int(m.group(1)) if m else None


def main():
    parser = argparse.ArgumentParser(
        description="Generate associate.txt from rgb/ and depth/ folders"
    )
    parser.add_argument(
        "--fps",
        type=float,
        required=True,
        help="Frame rate used to generate timestamps (e.g. 2.5)"
    )
    args = parser.parse_args()

    if args.fps <= 0:
        print("ERROR: fps must be > 0")
        sys.exit(1)

    rgb_files = sorted(glob.glob("rgb/color_*.jpg"))
    depth_files = sorted(glob.glob("depth/depth_*.png"))

    if not rgb_files:
        print("ERROR: No RGB images found in ./rgb/")
        sys.exit(1)

    if not depth_files:
        print("ERROR: No depth images found in ./depth/")
        sys.exit(1)

    rgb_map = {}
    for p in rgb_files:
        k = extract_index(p)
        if k is not None:
            rgb_map[k] = p

    depth_map = {}
    for p in depth_files:
        k = extract_index(p)
        if k is not None:
            depth_map[k] = p
            
    mask_files = sorted(glob.glob("masks/color_*_mask.png"))

    if not mask_files:
        print("ERROR: No mask images found in ./mask/")
        sys.exit(1)

    mask_map = {}
    for p in mask_files:
        m = re.search(r'color_(\d+)_mask\.png$', os.path.basename(p))
        if m:
            mask_map[int(m.group(1))] = p


    common_indices = sorted(set(rgb_map) & set(depth_map) & set(mask_map))

    print(f"RGB frames   : {len(rgb_map)}")
    print(f"Depth frames : {len(depth_map)}")
    print(f"Matched pairs: {len(common_indices)}")

    if not common_indices:
        print("ERROR: No matching RGB–depth indices found.")
        sys.exit(1)

    dt = 1.0 / args.fps

    with open("associate.txt", "w") as f:
        for i, idx in enumerate(common_indices):
            t = i * dt
            f.write(
                f"{t:.6f} {rgb_map[idx]} "
                f"{t:.6f} {depth_map[idx]} "
                f"{mask_map[idx]}\n"
            )

    print("associate.txt written successfully.")


if __name__ == "__main__":
    main()
