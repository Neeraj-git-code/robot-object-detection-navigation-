import os
import glob
import time
import csv
from ultralytics import YOLO

PT_PATH = "runs/detect/models/bdd100k_baseline/weights/best.pt"
ONNX_PATH = "runs/detect/models/bdd100k_baseline/weights/best.onnx"
OV_PATH = "runs/detect/models/bdd100k_baseline/weights/best_openvino_model"

IMAGE_DIR = "dataset/images/val"
IMAGE_SIZE = 640
NUM_IMAGES = 100
WARMUP = 5

images = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.jpg")))[:NUM_IMAGES]

def get_size(path):
    if os.path.isfile(path):
        return os.path.getsize(path) / (1024 * 1024)

    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total / (1024 * 1024)

def benchmark(name, path):
    print(f"\n{'='*50}")
    print(f"Testing: {name}")
    print(f"{'='*50}")

    model = YOLO(path)

    # Warm-up
    for img in images[:WARMUP]:
        model.predict(
            img,
            imgsz=IMAGE_SIZE,
            device="cpu",
            verbose=False
        )

    start = time.perf_counter()

    for img in images:
        model.predict(
            img,
            imgsz=IMAGE_SIZE,
            device="cpu",
            verbose=False
        )

    total_time = time.perf_counter() - start

    latency = total_time / len(images) * 1000
    fps = len(images) / total_time
    size = get_size(path)

    print(f"Images: {len(images)}")
    print(f"Total time: {total_time:.2f} s")
    print(f"Latency: {latency:.2f} ms/image")
    print(f"FPS: {fps:.2f}")
    print(f"Size: {size:.2f} MB")

    return {
        "Runtime": name,
        "Images": len(images),
        "Total_Time_s": round(total_time, 3),
        "Latency_ms": round(latency, 3),
        "FPS": round(fps, 3),
        "Model_Size_MB": round(size, 3)
    }

results = []

results.append(benchmark("PyTorch", PT_PATH))
results.append(benchmark("ONNX Runtime", ONNX_PATH))
results.append(benchmark("OpenVINO CPU", OV_PATH))

baseline_fps = results[0]["FPS"]

for result in results:
    result["Speedup_vs_PyTorch"] = round(
        result["FPS"] / baseline_fps, 3
    )

print("\n\nFINAL COMPARISON")
print("="*75)

for r in results:
    print(
        f"{r['Runtime']:15s} | "
        f"FPS: {r['FPS']:8.2f} | "
        f"Latency: {r['Latency_ms']:8.2f} ms | "
        f"Size: {r['Model_Size_MB']:7.2f} MB | "
        f"Speedup: {r['Speedup_vs_PyTorch']:5.2f}x"
    )

os.makedirs("results", exist_ok=True)

csv_path = "results/final_benchmark.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print(f"\nCSV saved to: {csv_path}")