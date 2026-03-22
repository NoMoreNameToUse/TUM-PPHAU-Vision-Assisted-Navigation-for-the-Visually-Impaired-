#!/usr/bin/env bash
set -e   # stop on first error

echo "===================================="
echo " Vision Navigation Full Pipeline"
echo "===================================="

TOTAL_START=$(date +%s)

# ---------------------------------------------------------
# helper: run + time a step
# ---------------------------------------------------------
run_step () {
  name="$1"
  shift

  echo
  echo "------------------------------------"
  echo "[RUN] $name"
  START=$(date +%s)

  "$@"

  END=$(date +%s)
  ELAPSED=$((END-START))
  printf "[DONE] %s (%.1f min | %ds)\n" "$name" "$(echo "$ELAPSED/60" | bc -l)" "$ELAPSED"
}

# ---------------------------------------------------------
# activate venv
# ---------------------------------------------------------
if [ -d ".venv" ]; then
  echo "[INFO] Activating virtualenv"
  source .venv/bin/activate
fi

# ---------------------------------------------------------
# dataset download
# ---------------------------------------------------------
DATA_ZIP="data/raw/final-recording-dataset-run2-2.zip"

if [ ! -f "$DATA_ZIP" ]; then
  echo "[INFO] Downloading dataset..."
  wget -c -P data/raw "https://syncandshare.lrz.de/dl/fiFBRpez2HNo5RCEryqtQY/final-recording-dataset-run2-2.zip"
fi

if [ ! -d "data/raw/final-recording-dataset-run2-2" ]; then
  echo "[INFO] Extracting dataset..."
  unzip -o "$DATA_ZIP" -d data/raw/
fi

# =========================================================
# PIPELINE
# =========================================================

run_step "YOLO inference" \
  python3 src/pipeline_yolo_inference.py

run_step "Prepare ORB dataset" \
  python3 src/pipeline_orbslam3_prepare_dataset.py

run_step "Run Masked ORB-SLAM3" \
  python3 src/pipeline_run_masked_orbslam3.py

run_step "Local guidance (MediaPipe)" \
  python3 src/pipeline_local_guidance_mediapipe.py

run_step "Global navigation" \
  python3 src/pipeline_run_global_navigation.py

run_step "Final visualization prep" \
  python3 src/pipeline_convert_orb_features_to_npz.py

run_step "Interactive GUI" \
  python3 src/pipeline_visualize_interactive_gui.py


TOTAL_END=$(date +%s)
TOTAL=$((TOTAL_END-TOTAL_START))

echo
echo "===================================="
printf " Pipeline finished successfully!\n Total time: %.1f min (%ds)\n" "$(echo "$TOTAL/60" | bc -l)" "$TOTAL"
echo "===================================="

