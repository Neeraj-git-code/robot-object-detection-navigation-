import zipfile
from pathlib import Path
from collections import Counter

zip_path = Path.home() / "Downloads" / "archive (1).zip"

print("Dataset archive:", zip_path)
print("Exists:", zip_path.exists())

with zipfile.ZipFile(zip_path) as z:
    names = z.namelist()

    print("\nTotal files:", len(names))

    print("\nFirst 30 files:")
    for name in names[:30]:
        print(name)

    image_files = [
        n for n in names
        if n.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    print("\nTotal images:", len(image_files))

    counts = Counter()
    for name in image_files:
        parts = name.split("/")
        if "100k" in parts:
            idx = parts.index("100k")
            if idx + 1 < len(parts):
                counts[parts[idx+1]] += 1

    print("\nImage counts by folder:")
    for folder, count in counts.items():
        print(f"{folder}: {count}")

    print("\nAnnotation files:")
    annotations = [
        n for n in names
        if n.lower().endswith((".json", ".xml", ".txt", ".yaml", ".yml"))
    ]

    for name in annotations[:50]:
        print(name)

    print("\nTotal annotation files:", len(annotations))
