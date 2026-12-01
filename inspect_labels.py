import zipfile
import json
from collections import Counter

zip_path = r"C:\Users\neeraj\Downloads\archive (1).zip"

annotation_files = [
    "bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_train.json",
    "bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_val.json"
]

with zipfile.ZipFile(zip_path) as z:
    for annotation_file in annotation_files:
        print("\n" + "=" * 60)
        print("FILE:", annotation_file)

        with z.open(annotation_file) as f:
            data = json.load(f)

        print("Number of annotated images:", len(data))

        categories = Counter()
        attributes = Counter()

        for image in data:
            for label in image.get("labels", []):
                categories[label.get("category", "unknown")] += 1

                for attr, value in label.get("attributes", {}).items():
                    attributes[f"{attr}: {value}"] += 1

        print("\nOBJECT CATEGORY COUNTS:")
        for category, count in categories.most_common():
            print(f"{category}: {count}")

        print("\nATTRIBUTE COUNTS:")
        for attribute, count in attributes.most_common(20):
            print(f"{attribute}: {count}")

        print("\nSAMPLE ANNOTATION:")
        for image in data[:2]:
            print(json.dumps(image, indent=2)[:2000])
