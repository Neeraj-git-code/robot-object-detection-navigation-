import zipfile
import json
import random
import cv2
import numpy as np
import shutil
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

ZIP_PATH = Path.home() / "Downloads" / "archive (1).zip"
OUTPUT_DIR = Path("dataset")

TRAIN_LIMIT = 2500
VAL_LIMIT = 500
SEED = 42

CLASS_MAP = {
    "car": 0,
    "traffic sign": 1,
    "traffic light": 2,
    "person": 3,
    "truck": 4,
    "bus": 5,
    "bike": 6,
    "rider": 7,
    "motor": 8,
    "train": 9
}

CLASS_NAMES = [
    "car",
    "traffic_sign",
    "traffic_light",
    "person",
    "truck",
    "bus",
    "bike",
    "rider",
    "motor",
    "train"
]

TRAIN_JSON = (
    "bdd100k_labels_release/bdd100k/labels/"
    "bdd100k_labels_images_train.json"
)

VAL_JSON = (
    "bdd100k_labels_release/bdd100k/labels/"
    "bdd100k_labels_images_val.json"
)

IMAGE_ROOT = "bdd100k/bdd100k/images/100k"

random.seed(SEED)

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_valid_images(annotation_data):

    valid = []

    for item in annotation_data:

        labels = item.get("labels", [])

        relevant_labels = [
            label for label in labels
            if label.get("category") in CLASS_MAP
            and label.get("box2d") is not None
        ]

        if relevant_labels:
            valid.append(item)

    return valid


def create_yolo_label(annotation, image_width, image_height):

    output_lines = []

    for label in annotation.get("labels", []):

        category = label.get("category")

        if category not in CLASS_MAP:
            continue

        box = label.get("box2d")

        if not box:
            continue

        x1 = float(box["x1"])
        y1 = float(box["y1"])
        x2 = float(box["x2"])
        y2 = float(box["y2"])

        # Clip coordinates to image boundaries

        x1 = max(0, min(x1, image_width))
        y1 = max(0, min(y1, image_height))

        x2 = max(0, min(x2, image_width))
        y2 = max(0, min(y2, image_height))

        box_width = x2 - x1
        box_height = y2 - y1

        if box_width <= 1 or box_height <= 1:
            continue

        center_x = (x1 + x2) / 2 / image_width
        center_y = (y1 + y2) / 2 / image_height

        normalized_width = box_width / image_width
        normalized_height = box_height / image_height

        class_id = CLASS_MAP[category]

        output_lines.append(
            f"{class_id} "
            f"{center_x:.6f} "
            f"{center_y:.6f} "
            f"{normalized_width:.6f} "
            f"{normalized_height:.6f}"
        )

    return output_lines


# ============================================================
# PROCESS DATASET SPLIT
# ============================================================

def process_split(zip_file, annotation_data, split_name, limit):

    candidates = get_valid_images(annotation_data)

    random.shuffle(candidates)

    selected = candidates[:limit]

    print(f"\n{'=' * 50}")
    print(f"{split_name.upper()} SPLIT")
    print(f"{'=' * 50}")

    print(f"Available annotated images: {len(candidates)}")
    print(f"Selected images: {len(selected)}")

    image_output = OUTPUT_DIR / "images" / split_name
    label_output = OUTPUT_DIR / "labels" / split_name

    # Remove previous generated dataset files
    # to prevent stale files from previous runs.

    if image_output.exists():
        shutil.rmtree(image_output)

    if label_output.exists():
        shutil.rmtree(label_output)

    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # BUILD IMAGE LOOKUP
    # --------------------------------------------------------

    base_path = f"{IMAGE_ROOT}/{split_name}/"

    image_lookup = {}

    for path in zip_file.namelist():

        if not path.startswith(base_path):
            continue

        if not path.lower().endswith(".jpg"):
            continue

        filename = Path(path).name

        image_lookup[filename] = path

    print(f"Images found in ZIP split: {len(image_lookup)}")

    # --------------------------------------------------------
    # PROCESS IMAGES
    # --------------------------------------------------------

    class_counts = {name: 0 for name in CLASS_NAMES}

    successful = 0
    missing = 0
    decode_failed = 0
    empty_labels = 0

    for index, annotation in enumerate(selected, start=1):

        filename = annotation["name"]

        # Find image regardless of nested folder structure

        image_path_in_zip = image_lookup.get(filename)

        if image_path_in_zip is None:

            print(f"Missing image: {filename}")
            missing += 1
            continue

        # Read image from ZIP

        image_bytes = zip_file.read(image_path_in_zip)

        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:

            print(f"Could not decode: {filename}")
            decode_failed += 1
            continue

        height, width = image.shape[:2]

        # Generate YOLO labels

        yolo_labels = create_yolo_label(
            annotation,
            width,
            height
        )

        if not yolo_labels:

            empty_labels += 1
            continue

        # Output paths

        output_image_path = image_output / filename

        output_label_path = label_output / (
            Path(filename).stem + ".txt"
        )

        # Save image

        with open(output_image_path, "wb") as f:
            f.write(image_bytes)

        # Save labels

        with open(output_label_path, "w") as f:
            f.write("\n".join(yolo_labels))

        # Count actual generated labels

        for line in yolo_labels:

            class_id = int(line.split()[0])

            class_name = CLASS_NAMES[class_id]

            class_counts[class_name] += 1

        successful += 1

        if index % 100 == 0:

            print(
                f"Processed {index}/{len(selected)} "
                f"| Successful: {successful}"
            )

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    print("\nSplit processing results:")

    print(f"Selected: {len(selected)}")
    print(f"Successfully processed: {successful}")
    print(f"Missing images: {missing}")
    print(f"Decode failures: {decode_failed}")
    print(f"Images with no valid boxes: {empty_labels}")

    print("\nClass annotation counts:")

    for class_name, count in class_counts.items():

        print(f"{class_name}: {count}")

    return successful


# ============================================================
# MAIN
# ============================================================

print("=" * 60)
print("BDD100K DATASET PREPARATION")
print("=" * 60)

print("ZIP:", ZIP_PATH)
print("Output:", OUTPUT_DIR.resolve())

if not ZIP_PATH.exists():

    raise FileNotFoundError(
        f"Dataset ZIP not found: {ZIP_PATH}"
    )

with zipfile.ZipFile(ZIP_PATH, "r") as z:

    print("\nLoading training annotations...")

    train_data = json.loads(
        z.read(TRAIN_JSON)
    )

    print("Loading validation annotations...")

    val_data = json.loads(
        z.read(VAL_JSON)
    )

    # Process training dataset

    train_successful = process_split(
        z,
        train_data,
        "train",
        TRAIN_LIMIT
    )

    # Process validation dataset

    val_successful = process_split(
        z,
        val_data,
        "val",
        VAL_LIMIT
    )


# ============================================================
# CREATE DATA.YAML
# ============================================================

yaml_content = f"""path: {OUTPUT_DIR.resolve().as_posix()}
train: images/train
val: images/val

names:
"""

for index, name in enumerate(CLASS_NAMES):

    yaml_content += f"  {index}: {name}\n"


yaml_path = OUTPUT_DIR / "data.yaml"

with open(yaml_path, "w") as f:

    f.write(yaml_content)


# ============================================================
# FINAL VERIFICATION
# ============================================================

train_images = list(
    (OUTPUT_DIR / "images" / "train").glob("*.jpg")
)

val_images = list(
    (OUTPUT_DIR / "images" / "val").glob("*.jpg")
)

train_labels = list(
    (OUTPUT_DIR / "labels" / "train").glob("*.txt")
)

val_labels = list(
    (OUTPUT_DIR / "labels" / "val").glob("*.txt")
)


print("\n")
print("=" * 60)
print("DATASET PREPARATION COMPLETE")
print("=" * 60)

print(f"\nTraining images: {len(train_images)}")
print(f"Training labels: {len(train_labels)}")

print(f"\nValidation images: {len(val_images)}")
print(f"Validation labels: {len(val_labels)}")

print("\nDataset location:")
print(OUTPUT_DIR.resolve())

print("\nConfiguration:")
print(yaml_path.resolve())

print("\nDataset structure:")

print("""
dataset/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── data.yaml
""")

print("\nNext step: YOLO model training")