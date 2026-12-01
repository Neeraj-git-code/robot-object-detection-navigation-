from ultralytics import YOLO
import cv2
import os

# ---------------- CONFIGURATION ----------------

MODEL_PATH = "runs/detect/models/bdd100k_baseline/weights/best.pt"
SOURCE = "dataset/images/val"

OUTPUT_DIR = "results/distance_estimation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CONFIDENCE = 0.25

# Approximate horizontal camera FOV
IMAGE_WIDTH = 1280
HORIZONTAL_FOV_DEGREES = 70

import math

FOCAL_LENGTH_PIXELS = IMAGE_WIDTH / (
    2 * math.tan(math.radians(HORIZONTAL_FOV_DEGREES / 2))
)

# Approximate real-world object heights (meters)
OBJECT_HEIGHTS = {
    "car": 1.5,
    "traffic_sign": 0.8,
    "traffic_light": 0.8,
    "person": 1.7,
    "truck": 3.0,
    "bus": 3.2,
    "bike": 1.2,
    "rider": 1.7,
    "motor": 1.2,
    "train": 3.5
}

# ---------------- LOAD MODEL ----------------

model = YOLO(MODEL_PATH)

print("Model loaded successfully!")
print(f"Estimated focal length: {FOCAL_LENGTH_PIXELS:.2f} pixels")

# ---------------- INFERENCE ----------------

results = model.predict(
    source=SOURCE,
    conf=CONFIDENCE,
    imgsz=640,
    device="cpu",
    save=False
)

# ---------------- DISTANCE ESTIMATION ----------------

for result in results:

    image = result.orig_img.copy()

    for box in result.boxes:

        class_id = int(box.cls[0])
        class_name = model.names[class_id]

        confidence = float(box.conf[0])

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        bbox_height = y2 - y1

        if bbox_height <= 0:
            continue

        if class_name not in OBJECT_HEIGHTS:
            continue

        real_height = OBJECT_HEIGHTS[class_name]

        distance = (
            real_height * FOCAL_LENGTH_PIXELS
        ) / bbox_height

        label = f"{class_name} {confidence:.2f} | {distance:.1f} m"

        # Draw bounding box
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Draw label background
        text_size = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            2
        )[0]

        cv2.rectangle(
            image,
            (x1, y1 - text_size[1] - 10),
            (x1 + text_size[0], y1),
            (0, 255, 0),
            -1
        )

        # Draw label
        cv2.putText(
            image,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            2
        )

        print(
            f"{class_name:15s} "
            f"Confidence: {confidence:.2f} "
            f"Distance: {distance:.2f} m"
        )

    # Save annotated image
    filename = os.path.basename(result.path)

    output_path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    cv2.imwrite(output_path, image)

print("\nDistance estimation completed!")
print(f"Output saved in: {OUTPUT_DIR}")