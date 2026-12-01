# Object Detection and Distance Estimation for Robotics Navigation

## Project Overview

This project develops a camera-based perception pipeline for robotics navigation using **YOLO11n** and a prepared subset of the **BDD100K** driving dataset. The system detects road-relevant objects, estimates approximate object distances using monocular camera geometry, and evaluates CPU inference performance across PyTorch, ONNX Runtime, and OpenVINO.

An optional Bird's-Eye View (BEV) visualization is also included using planar homography with OpenCV.

**GitHub repository:** https://github.com/Neeraj-git-code/robot-object-detection-navigation-

## Main Components

- Object detection using YOLO11n.
- Transfer learning from pretrained YOLO11n weights.
- BDD100K subset preparation and YOLO-format annotation handling.
- Monocular distance estimation from detected bounding-box geometry.
- Model export and inference using ONNX Runtime.
- CPU inference benchmarking using PyTorch, ONNX Runtime, and OpenVINO.
- Road-region perspective transformation using OpenCV homography.

## Dataset

A subset of BDD100K was prepared for this project.

| Dataset split | Number of images |
|---|---:|
| Training | 2,500 |
| Validation | 500 |
| **Total** | **3,000** |

The ten detection classes are:

`car`, `traffic_sign`, `traffic_light`, `person`, `truck`, `bus`, `bike`, `rider`, `motor`, and `train`.

The dataset images and label files are not included in this repository. They must be prepared separately, and the paths in `dataset/data.yaml` must be configured for the local environment.

## Model Training

The detector was initialized from pretrained YOLO11n weights and fine-tuned on the prepared BDD100K subset.

| Training parameter | Value |
|---|---:|
| Model | YOLO11n |
| Initialization | Pretrained weights (transfer learning) |
| Epochs | 20 |
| Image size | 640 × 640 |
| Batch size | 4 |
| Device | CPU |
| Training images | 2,500 |
| Validation images | 500 |

Example training command:

```powershell
yolo detect train model=yolo11n.pt data=dataset/data.yaml epochs=20 imgsz=640 batch=4 device=cpu workers=2 project=models name=bdd100k_baseline
```

## Object Detection Results

The model was evaluated on the 500-image validation split.

| Evaluation metric | Result |
|---|---:|
| Precision | 0.535 |
| Recall | 0.308 |
| mAP@50 | 0.325 |
| mAP@50–95 | 0.180 |

These results describe the trained model on the selected dataset subset and should not be interpreted as performance on the full BDD100K dataset.

## Monocular Distance Estimation

Approximate object distance is calculated using the pinhole-camera relationship:

\[
D = \frac{H \times f_{px}}{h_{px}}
\]

where:

- \(D\) is the estimated distance to the object.
- \(H\) is the assumed real-world height of the object.
- \(f_{px}\) is the camera focal length expressed in pixels.
- \(h_{px}\) is the detected bounding-box height in pixels.

The implementation uses an assumed horizontal field of view of approximately 70 degrees and class-specific object-height assumptions. The resulting distances are **approximate estimates**; they have not been independently validated against ground-truth distance measurements. Camera calibration and measured reference distances would be required for a quantitative accuracy evaluation.

## CPU Inference Benchmark

The trained model was benchmarked using the same 100 validation images, with five warm-up images per runtime, on an **Intel Core Ultra 5 125H** CPU.

| Runtime | FPS | Latency (ms/image) | Model size (MB) |
|---|---:|---:|---:|
| PyTorch | 19.11 | 52.34 | 5.23 |
| ONNX Runtime | 20.50 | 48.77 | 10.18 |
| OpenVINO CPU | 20.65 | 48.43 | 10.32 |

OpenVINO achieved approximately 8.1% higher throughput than the PyTorch baseline in this benchmark run. The result is specific to the tested hardware and software configuration.

**Benchmark notes:**

- CPU-only inference was measured.
- No CUDA/GPU benchmark was performed.
- INT8 quantization and model pruning were not performed.
- Exported model file sizes were larger than the original PyTorch checkpoint in this experiment.

The raw comparison is available in `results/final_benchmark.csv`.

## Bird's-Eye View Transformation

The optional BEV component transforms a selected road region using OpenCV:

- `cv2.getPerspectiveTransform()`
- `cv2.warpPerspective()`

The transformation uses a planar homography to map a selected quadrilateral in the original image to a top-down-like view.

This is a **qualitative perspective-transformation demonstration**, not a calibrated metric map, 3D reconstruction, or LiDAR-based result. Its quality depends on the selected road-region points and the approximately planar-road assumption.

## Project Structure

```text
robot-object-detection-navigation-/
├── dataset/
│   └── data.yaml
├── src/
│   ├── benchmark_models.py
│   ├── bird_eye_view.py
│   ├── distance_estimation.py
│   └── final_benchmark.py
├── results/
│   ├── bird_eye/
│   ├── distance_estimation_examples/
│   └── final_benchmark.csv
├── inspect_dataset.py
├── inspect_labels.py
├── prepare_dataset.py
├── requirements.txt
└── .gitignore
```

## Installation and Setup

Create a virtual environment:

```powershell
python -m venv venv
```

Activate it in Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
pip install -r requirements.txt
```

Prepare the BDD100K subset and update `dataset/data.yaml` with the local dataset paths before running training, validation, or inference scripts.

## Limitations

- The project uses a subset of BDD100K rather than the full dataset.
- Detection performance is affected by subset size, class distribution, occlusion, and small or distant objects.
- Distance estimates depend on assumed object dimensions and camera parameters.
- Distance estimates have not been validated against ground-truth ranges.
- The BEV output is an approximate planar homography visualization.
- Benchmark results are specific to the tested CPU and software versions.
- No GPU benchmark, INT8 quantization, or pruning experiment was performed.

## Future Improvements

- Expand the training dataset and improve class balance.
- Further tune the detector and evaluate it on additional driving scenes.
- Calibrate the camera and compare estimated distances with measured reference distances.
- Investigate INT8 quantization or structured pruning and report before-and-after accuracy, latency, and model size.
- Repeat runtime benchmarks and report variation across multiple runs.
- Improve road-region selection and use calibrated ground-plane correspondences for metric BEV.
- Integrate perception outputs with a mobile-robot navigation or obstacle-avoidance system.

## Contact

Name: Neeraj R V  
Phone:6381364668  
Email: neerajvijayan05@gmail.com  
GitHub: [Neeraj-git-code](https://github.com/Neeraj-git-code)
