# Object Detection and Distance Estimation for Robotics Navigation

## 1. Project Overview

This project develops a camera-based perception system for robotics navigation using YOLO11n and a subset of the BDD100K driving dataset.

The system detects road-related objects, estimates their approximate distances using monocular camera geometry, and evaluates inference performance across different CPU runtimes.

## 2. Project Components

- Object detection using YOLO11n.
- Transfer learning using pretrained weights.
- BDD100K dataset preparation and annotation conversion.
- Monocular distance estimation using bounding-box geometry.
- Model export and inference using ONNX Runtime.
- CPU inference optimization and benchmarking using OpenVINO.
- Bird's-Eye View visualization using OpenCV planar homography.

## 3. Dataset

A subset of BDD100K was prepared for this project.

| Dataset split | Images |
|---|---:|
| Training | 2,500 |
| Validation | 500 |
| Total | 3,000 |

**Detection classes:**

Car, Traffic Sign, Traffic Light, Person, Truck, Bus, Bike, Rider, Motor and Train.

The dataset images and labels are not included in this repository. They must be prepared separately before running the training or evaluation scripts.

## 4. Model Training

- Model: YOLO11n
- Initialization: Pretrained weights (transfer learning)
- Training epochs: 20
- Image size: 640 × 640
- Batch size: 4
- Execution device: CPU

### Training command

```powershell
yolo detect train model=yolo11n.pt data=dataset/data.yaml epochs=20 imgsz=640 batch=4 device=cpu workers=2 project=models name=bdd100k_baseline
```

## 5. Object Detection Results

The trained model was evaluated on 500 validation images.

| Evaluation metric | Result |
|---|---:|
| Precision | 0.535 |
| Recall | 0.308 |
| mAP@50 | 0.325 |
| mAP@50–95 | 0.180 |

## 6. Monocular Distance Estimation

Approximate object distance is calculated using the pinhole-camera relationship:

\[
D = \frac{H \times f_{px}}{h_{px}}
\]

Where:

- D: Estimated distance to the object.
- H: Assumed real-world object height.
- f_px: Camera focal length in pixels.
- h_px: Detected bounding-box height in pixels.

The implementation uses an assumed camera field of view and class-specific object heights. The resulting distances are approximate and have not been independently validated against ground-truth measurements.

## 7. CPU Inference Benchmark

The trained model was evaluated using PyTorch, ONNX Runtime and OpenVINO on an Intel Core Ultra 5 125H CPU.

The comparison used 100 validation images and five warm-up images.

| Runtime | FPS | Latency |
|---|---:|---:|
| PyTorch | 19.11 | 52.34 ms |
| ONNX Runtime | 20.50 | 48.77 ms |
| OpenVINO CPU | 20.65 | 48.43 ms |

OpenVINO achieved approximately 8.1% higher throughput than the PyTorch baseline in this benchmark.

No CUDA/GPU benchmark was performed. INT8 quantization and model pruning were not performed.

## 8. Bird's-Eye View Transformation

An optional perspective transformation was implemented using OpenCV:

- `cv2.getPerspectiveTransform()`
- `cv2.warpPerspective()`

A selected road region is mapped into a top-down-like representation using planar homography.

This is a qualitative visualization and not a calibrated metric map or 3D reconstruction.

## 9. Project Structure

```text
robot-object-detection-navigation-/
│
├── dataset/
│   └── data.yaml
│
├── src/
│   ├── distance_estimation.py
│   ├── benchmark_models.py
│   ├── final_benchmark.py
│   └── bird_eye_view.py
│
├── results/
│   ├── bird_eye/
│   ├── distance_estimation_examples/
│   └── final_benchmark.csv
│
├── inspect_dataset.py
├── inspect_labels.py
├── prepare_dataset.py
├── requirements.txt
└── .gitignore
```

## 10. Installation and Setup

Create a Python virtual environment:

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Prepare the BDD100K subset and configure `dataset/data.yaml` with the local dataset paths before executing the project scripts.

## 11. Limitations

- The experiment uses a subset of the full BDD100K dataset.
- Detection performance is limited by dataset size and class distribution.
- Monocular distance estimates depend on assumed object dimensions and camera parameters.
- The Bird's-Eye View transformation is approximate and depends on ROI selection.
- Benchmark results are specific to the tested CPU and software configuration.

## 12. Future Improvements

- Expand the dataset and improve class balance.
- Improve detection performance through further training and tuning.
- Calibrate the camera for more reliable distance estimation.
- Validate estimated distances against measured reference distances.
- Explore INT8 quantization and structured pruning.
- Improve road-region estimation for more reliable BEV generation.
- Integrate perception outputs with a mobile robot navigation system.

## 13. Technologies Used

Python, Ultralytics YOLO11n, PyTorch, BDD100K, OpenCV, NumPy, ONNX Runtime and OpenVINO.
