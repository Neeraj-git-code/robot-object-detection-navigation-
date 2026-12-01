import time
import os
import glob
from ultralytics import YOLO

PT_MODEL = "runs/detect/models/bdd100k_baseline/weights/best.pt"
ONNX_MODEL = "runs/detect/models/bdd100k_baseline/weights/best.onnx"

IMAGE_DIR = "dataset/images/val"
NUM_IMAGES = 100
WARMUP = 5
IMAGE_SIZE = 640

images = glob.glob(os.path.join(IMAGE_DIR, "*.jpg"))[:NUM_IMAGES]

def benchmark(model_path, model_name):
    print(f"\nBenchmarking: {model_name}")

    model = YOLO(model_path)

    # Warm-up
    for img in images[:WARMUP]:
        model.predict(img, imgsz=IMAGE_SIZE, device="cpu", verbose=False)

    # Timed inference
    start = time.perf_counter()

    for img in images:
        model.predict(img, imgsz=IMAGE_SIZE, device="cpu", verbose=False)

    elapsed = time.perf_counter() - start

    avg_latency = (elapsed / len(images)) * 1000
    fps = len(images) / elapsed
    model_size = os.path.getsize(model_path) / (1024 * 1024)

    print(f"Images tested: {len(images)}")
    print(f"Total time: {elapsed:.2f} seconds")
    print(f"Average latency: {avg_latency:.2f} ms/image")
    print(f"FPS: {fps:.2f}")
    print(f"Model size: {model_size:.2f} MB")

    return fps, avg_latency, model_size


pt_results = benchmark(PT_MODEL, "PyTorch Baseline")
onnx_results = benchmark(ONNX_MODEL, "ONNX Runtime")

print("\n========== COMPARISON ==========")

print(f"PyTorch FPS: {pt_results[0]:.2f}")
print(f"ONNX FPS:    {onnx_results[0]:.2f}")

improvement = ((onnx_results[0] - pt_results[0]) / pt_results[0]) * 100

print(f"FPS improvement: {improvement:.2f}%")
print("==============================")