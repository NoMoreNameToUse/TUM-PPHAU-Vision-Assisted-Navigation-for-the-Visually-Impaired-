from pathlib import Path
import cv2


# =========================================================
# PATHS (hardcoded on purpose)
# =========================================================

# this repo (same logic as your dataset prep script)
ROOT = Path(__file__).resolve().parents[1]

# dataset produced by your pipeline
DATASET_ROOT = ROOT / "data/results/orbslam3-masked-dataset"
FEATURES_FILE = ROOT / "data/results/orbslam3-slam-results/orb_features.txt"
ASSOCIATE_FILE = DATASET_ROOT / "associate.txt"


# =========================================================
# Parse ORB feature dump
# =========================================================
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


# =========================================================
# Parse associate.txt (your format)
# t rgb t depth mask
# =========================================================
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


# =========================================================
# Main
# =========================================================
def main():
    print("===================================")
    print("ORB Feature Visualization")
    print("Controls:")
    print("  r → toggle rejected")
    print("  g → toggle accepted")
    print("  m → toggle mask overlay")
    print("  space → pause")
    print("  esc → quit")
    print("===================================")
    print("Loading all files... This could take some time...")

    features = parse_features(FEATURES_FILE)
    entries = parse_associate(ASSOCIATE_FILE)

    show_rejected = True
    show_accepted = True
    show_mask = True
    paused = False

    frame_id = 0

    while True:

        if not paused:
            if frame_id >= len(entries):
                break

            rgb_rel, mask_rel = entries[frame_id]

            if frame_id not in features:
                frame_id += 1
                continue

            img = cv2.imread(str(DATASET_ROOT / rgb_rel))
            mask = cv2.imread(str(DATASET_ROOT / mask_rel), 0)

            if img is None:
                frame_id += 1
                continue

            # -----------------------------
            # mask overlay toggle
            # -----------------------------
            if show_mask and mask is not None:
                overlay = img.copy()
                overlay[mask == 255] = (0, 255, 255)
                img = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)

            pts = features[frame_id]

            accepted = 0
            rejected = 0

            for (x, y, octave, mpid) in pts:

                x = int(x)
                y = int(y)
                s = 4 #+ octave

                if mpid >= 0:
                    accepted += 1
                    if not show_accepted:
                        continue
                    color = (0, 255, 0)

                else:
                    rejected += 1
                    if not show_rejected:
                        continue
                    color = (0, 0, 255)

                cv2.circle(img, (x, y), 1, color, -1)
                cv2.rectangle(img, (x - s, y - s), (x + s, y + s), color, 1)

            cv2.putText(
                img,
                f"Frame {frame_id} | used={accepted} rej={rejected}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
            )

            cv2.imshow("ORB Features + Mask", img)

            frame_id += 1

        key = cv2.waitKey(30) & 0xFF

        if key == 27:  # ESC
            break
        elif key == ord('r'):
            show_rejected = not show_rejected
            print("show_rejected =", show_rejected)
        elif key == ord('g'):
            show_accepted = not show_accepted
            print("show_accepted =", show_accepted)
        elif key == ord('m'):
            show_mask = not show_mask
            print("show_mask =", show_mask)
        elif key == ord(' '):
            paused = not paused
            print("paused =", paused)

    cv2.destroyAllWindows()



if __name__ == "__main__":
    main()
