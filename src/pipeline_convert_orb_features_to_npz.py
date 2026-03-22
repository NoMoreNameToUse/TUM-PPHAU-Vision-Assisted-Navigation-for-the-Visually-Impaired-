import numpy as np
from pathlib import Path
from tqdm import tqdm

ORB_TXT = Path("data/results/orbslam3-slam-results/orb_features.txt")
OUT = Path("data/results/orbslam3-slam-results/orb_features_compact.npz")


def parse_and_convert():

    frames = {}
    current = None

    print("Converting ORB features → compact npz (with octave)...")

    with open(ORB_TXT) as f:
        for line in tqdm(f):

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

    packed = {}

    for k, pts in frames.items():

        if not pts:
            continue

        arr = np.array(pts, dtype=[
            ("x", np.float32),
            ("y", np.float32),
            ("octave", np.uint8),
            ("mpid", np.int32),
        ])

        packed[str(k)] = arr

    np.savez_compressed(OUT, **packed)

    print("Saved →", OUT)


if __name__ == "__main__":
    parse_and_convert()
