============================================================
Modified Files for YOLOv8-Masked ORB-SLAM3
============================================================

Author: Youyuan Cui
Date: 2026-01
Project: Human Activities Understanding / RGB-D SLAM with segmentation masks

------------------------------------------------------------
1. Purpose
------------------------------------------------------------

These files contain minimal modifications and utilities added on top of
YOLOv8-Masked ORB-SLAM3 to enable:

- Stable RGB-D SLAM with instance-segmentation masks
- Robust handling of sparse / imperfect masks
- Export of map points and camera trajectory for external visualization
  (e.g. CloudCompare)

------------------------------------------------------------
2. Files Included
------------------------------------------------------------

Place these files into the same relative locations inside the repo:

- include/System.h
- src/System.cc
- Examples/RGB-D/rgbd_tum_masked.cc

------------------------------------------------------------
3. Dataset Requirements
------------------------------------------------------------

Associate file must be 5 columns:

timestamp rgb_path timestamp depth_path mask_path

Example:
0.050000 rgb/color_00001.jpg 0.050000 depth/depth_00001.png masks/color_00001_mask.png

------------------------------------------------------------
4. Build Notes
------------------------------------------------------------

- Use system GCC/G++ (Ubuntu 20.04 default)
- Use system OpenCV (apt, opencv4)
- Build with C++14
- Avoid linking conda OpenCV / conda libstdc++

------------------------------------------------------------
5. Run Command (example)
------------------------------------------------------------

./Examples/RGB-D/rgbd_tum_masked \
  Vocabulary/ORBvoc.txt \
  <SEQ>/camera.yaml \
  <SEQ> \
  <SEQ>/associate.txt

------------------------------------------------------------
6. Common Failure Cause
------------------------------------------------------------

If Sophus reports NaN (SO3::exp failed), typical causes:
- masks too sparse / wrong semantics (need invert or dilation)
- invalid depth values (e.g. 65535 should be treated as invalid)

============================================================
