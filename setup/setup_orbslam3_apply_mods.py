#!/usr/bin/env python3

from pathlib import Path
import shutil
import sys
import yaml

# --------------------------------------------------
# Repo root
# --------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
# --------------------------------------------------
# Config
# --------------------------------------------------
CONFIG_FILE = ROOT / "config/configuration.yml"

if not CONFIG_FILE.exists():
    sys.exit(f"Missing config file: {CONFIG_FILE}")

with open(CONFIG_FILE) as f:
    CONFIG = yaml.safe_load(f)

root_repo = Path(CONFIG["slam_root"]).expanduser()


SCRIPT_DIR = Path(__file__).resolve().parent
local_mods = SCRIPT_DIR.parent / "external" / "orbslam3_patch_ultimate"

# local filename  ->  destination path inside repo
FILES = {
    "System.h": "include/System.h",
    "System.cc": "src/System.cc",
    "rgbd_tum_masked.cc": "Examples/RGB-D/rgbd_tum_masked.cc",
    "Tracking.cc": "src/Tracking.cc",
}


def copy_with_backup(src: Path, dst: Path):
    if not src.exists():
        raise FileNotFoundError(f"Missing local file: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.exists():
        backup = dst.with_suffix(dst.suffix + ".bak")
        shutil.copy2(dst, backup)
        print(f"Backup created: {backup}")

    shutil.copy2(src, dst)
    print(f"✓ Replaced: {dst}")


def main():
    if not root_repo.exists():
        print(f"❌ Repo path not found: {root_repo}")
        sys.exit(1)

    print(f"Applying modifications to:\n  {root_repo}\n")

    for local_name, dest_rel in FILES.items():
        src = local_mods / local_name
        dst = root_repo / dest_rel
        copy_with_backup(src, dst)

    print("\nDone ✓")


if __name__ == "__main__":
    main()
