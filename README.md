# PPHAU Group C Submission

## Getting Started
The following has been tested on Ubuntu 24.04 LTS, using python 3.13. Running with a RTX4050 laptop

### Clone the Repository 

In your target folder, open a terminal and paste 

`git clone https://gitlab.lrz.de/hai-group/students/pphau/wise251/groupc/vision-assisted-navigation-for-the-visually-impaired.git`

In order to clone the repository 

Enter the repository by typing 

`cd vision-assisted-navigation-for-the-visually-impaired`

* Note: Sometimes space in parent folder naming can cause issue, so make sure the folder names does not contain spaces. 

### Create Virtual Environments 

Create a new virtual environment via 

`python3 -m venv .venv`

and activate it using 

`source .venv/bin/activate`

note that if conda base is still active deactivate it using 

`conda deactivate`

### Install Dependencies

Download script dependencies

automatically download all dependencies using requirments.txt by 

`pip install -r requirements.txt`

or manually install the newest fitting version

```
pip install -U ultralytics
pip install opencv-python
pip install numpy
pip install viser
pip install PyYAML
pip install scipy
pip install plotly
pip install mediapipe
pip install customtkinter
pip install scikit-image
pip install piper-tts
pip install pathvalidate
pip install sounddevice
```

### Download Original Dataset

Download the compressed dataset [here](https://syncandshare.lrz.de/getlink/fiFBRpez2HNo5RCEryqtQY/final-recording-dataset-run2-2.zip) from lrz sync and share and manually decompress into data/raw or simply use the following command: 

```
wget -c -P data/raw "https://syncandshare.lrz.de/dl/fiFBRpez2HNo5RCEryqtQY/final-recording-dataset-run2-2.zip"

unzip data/raw/final-recording-dataset-run2-2.zip -d data/raw/
```


### Install external program

For users who do not wish to setup the Masked_ORB_SLAM3 we also provide a [precomputed result](https://syncandshare.lrz.de/getlink/fiRGHvskjGJU3dX9Ggn8Qs/orbslam3-slam-results.zip) for download on lrz sync and share. 
Simply move the decompressed folder into `data/results` and skip running `pipeline_run_masked_orbslam3.py`.

Pull and build Masked_ORB_SLAM3 including all its dependency 
```
git clone https://github.com/labourer-Lucas/YOLOv8_Masked_ORB_SLAM3
```

* Note: As we are using our own YOLOv11 masks with ORB-SLAM3, you do not need to install the python part of the repository above , e.g conda and YOLOv8 

It is highly recommended to build ORB_SLAM3 on its own and confirm function first.
```
git clone https://github.com/UZ-SLAMLab/ORB_SLAM3
```

Once you have cloned the Masked_ORB_SLAM3 repository and before build using the `build.sh` file, apply our patches by first modifying `config/configuration.yml` with the Masked_ORB_SLAM3 root folder path and then running 

```
python3 setup/setup_orbslam3_apply_mods.py
```

Then build the Masked_ORB_SLAM3 under its root folder using 
```
chmod +x build.sh
./build.sh
```

Note: If direct build did not succeed, here are some possible tips: 
- Use system GCC/G++ (Ubuntu 20.04 default)
- Use system OpenCV (apt, opencv4)
- Build with C++14
- Avoid linking conda OpenCV / conda libstdc++

#### Text to Speech 

We use the piper tts for audio guidance. Download its dependency and model with

```
sudo apt install espeak-ng ffmpeg
python3 -m piper.download_voices en_US-lessac-medium --download-dir model/piper-tts
```

You can also install espeak for audio navigation as a backup as its more resillient.

```
sudo apt-get install libttspico-utils
```

### Run the pipeline
Although the whole pipeline is in theory realtime capable, due to the recorded datasets, ros1 compatibility, lab course timeline restriction, personal hardware speed and VRAM limitation, it is decided to process the data in image form individually and display the results in a coherent GUI at the end. Running the whole pipeline on a Laptop with a RTX4060 Mobile with 6GB VRAM 35W TDP already results in the whole pipeline being completed in 1046 Seconds whereas the 20fps video itself takes 528S @ 20fps with 10556 frames total. This means even with less performance then for example a jetson orin nano with 8GB VRAM and dedicated architecture and without any optimization and overhead the pipeline is in theory already capable of running 10+ fps, which proofs it real time capability. 

#### Run it all! 
The easiest way to run all the scripts is via the provided run_all.sh shell script. 

To execute the complete pipeline with inbuild pipeline stage benchmarking, simply run 
```
chmod +x run_all.sh
./run_all.sh
```
This will download and extract the demo automatically if not already exist, enter into the venv, execute each pipeline stage individually and provide execution duration for each pipeline. 

Note that the pipeline time only include YOLO Inference time, ORB-SLAM3 Inference time and Navigation Inference time. The Mediapipe Pipeline uses the YOLO model directly again due to easier task distribution and as mediapipe is very light and this will be runned in parallel to ORB-SLAM3 it is not included in the pipeline time. 

#### YOLO Segmentation Inference 

* run yolo v11 segmentation model inferece on dataset by executing 

```
python3 src/pipeline_yolo_inference.py
```

Results will be saved under data/results/yolo-inference-result

#### Run Custom Masked-ORB-SLAM3

prepare the masked orbslam3 daset by running 

```
python3 src/pipeline_orbslam3_prepare_dataset.py
```

* Prepared Dataset will be saved under data/results/orbslam3-masked-dataset

run masked orbslam3 by executing

```
python3 src/pipeline_run_masked_orbslam3.py
```

* Results will be saved under data/results/orbslam3-slam-results

For users who do not wish to setup the Masked_ORB_SLAM3 we also provide a [precomputed result](https://syncandshare.lrz.de/getlink/fiRGHvskjGJU3dX9Ggn8Qs/orbslam3-slam-results.zip) for download on lrz sync and share. 
Note that `pipeline_orbslam3_prepare_dataset.py` is still required to be runned for later stages.

Tip: If Sophus reports NaN (SO3::exp failed), typical causes:
- masks too sparse / wrong semantics (need invert or dilation)
- invalid depth values (e.g. 65535 should be treated as invalid)
Personally I find this very rare and sometime I only need to rerun the command again and it would succeed. If not one can also rerun all the steps above and it normally will succeed. 

#### Run Mediapipe Local Navigation and Object Interaction Tracking

run local navigation and object tracking by 

```
python3 src/pipeline_local_guidance_mediapipe.py
```

* Results will be saved under data/results/mediapipe-local-guidance

#### Run Global Navigation Planning 

run global navigation and object tracking by 

```
python3 src/pipeline_run_global_navigation.py
```
Note: Due to a late departure of one of our team members, the automated pipeline for generating the required files is missing. Therefore, we include all necessary files for the demo example directly in the repository under data/results/temp-navigation-out. These files were manually derived from the other outputs, as implementing the pipeline was not feasible given the lack of source code and the limited time available for proper takeover and integration. The global navigation is still needed for generating the navigation frames. 

Due to the aformentioned issue, please delete the generated replay_nav_log.txt and restore the replay_nav_log.txt.bak by removing .bak from the filename.

#### Visualize Result So Far (In Progress)

Visualize YOLO result by opening the prediction video under `data/results/yolo-inference-result` or run the following from repo root directory
```
xdg-open data/results/yolo-inference-result/prediction_video.mp4
```

Visualize the ORB Feature point and masks used by running 
```
python3 src/pipeline_visualize_orb_features.py
```

Visualize the pointcloud and movement in 3D by running 
```
python3 src/pipeline_visualize_pointcloud.py
```
And opening your local host `http://localhost:8080` or clicking on the link in the terminal


Visualize the map by running
```
python3 src/pipeline_visualize_map_experimental.py
```
#### Final Visualization

In order to reduce loading time due to a way too detailed SLAM feature point output, we generate a compact orb feature set using
```
python3 src/pipeline_convert_orb_features_to_npz.py
```

Run the final interactive navigation using
```
python3 src/pipeline_visualize_interactive_gui.py
```


