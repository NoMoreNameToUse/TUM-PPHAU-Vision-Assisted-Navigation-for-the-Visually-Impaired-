from pathlib import Path
import subprocess
import shutil
import sys
import yaml


# --------------------------------------------------
# Repo paths
# --------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "data/results/orbslam3-masked-dataset"

CAMERA = DATASET / "camera.yaml"
ASSOC = DATASET / "associate.txt"

RESULTS_DIR = ROOT / "data/results/orbslam3-slam-results"

# --------------------------------------------------
# Config
# --------------------------------------------------
CONFIG_FILE = ROOT / "config/configuration.yml"

if not CONFIG_FILE.exists():
    sys.exit(f"Missing config file: {CONFIG_FILE}")

with open(CONFIG_FILE) as f:
    CONFIG = yaml.safe_load(f)

SLAM_ROOT = Path(CONFIG["slam_root"]).expanduser()

# --------------------------------------------------
# ORB-SLAM paths
# --------------------------------------------------
BINARY = SLAM_ROOT / "Examples/RGB-D/rgbd_tum_masked"
VOCAB = SLAM_ROOT / "Vocabulary/ORBvoc.txt"

CAM_TRAJ = SLAM_ROOT / "CameraTrajectory.txt"
KEY_TRAJ = SLAM_ROOT / "KeyFrameTrajectory.txt"
ORB_FEAT = SLAM_ROOT / "orb_features.txt"
SPARSE_POINTCLOUD = DATASET / "map_points.ply"

def quote(s: str) -> str:
    return f'"{s}"' if " " in s else s



# --------------------------------------------------
# Run SLAM
# --------------------------------------------------
def run_slam():
    if not BINARY.exists():
        sys.exit(f"Binary not found: {BINARY}")

    cmd = [
        str(BINARY),
        str(VOCAB),
        str(CAMERA),
        str(DATASET),
        str(ASSOC),
    ]

    print("\n🚀 Running masked ORB-SLAM3:\n")
    print("\n Command Used: \n")
    print(" ".join(quote(c) for c in cmd))
    print()

    try:
        subprocess.run(cmd, cwd=SLAM_ROOT, check=True)
    except subprocess.CalledProcessError:
        print("ORB-SLAM exited. Continuing...")


# --------------------------------------------------
# Collect outputs
# --------------------------------------------------
def collect_results():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for src in [CAM_TRAJ, KEY_TRAJ, ORB_FEAT, SPARSE_POINTCLOUD]:
        if not src.exists():
            print(f"⚠️  Missing output file: {src.name}")
            continue

        dst = RESULTS_DIR / src.name
        shutil.copy2(src, dst)
        print(f"✔ copied {src.name} → {dst}")

# --------------------------------------------------
# Main
# --------------------------------------------------
def main():
    run_slam()
    collect_results()
    print("\n✔ Trajectories saved to data/results/orbslam3-slam-results/")


if __name__ == "__main__":
    main()
