from datasets import load_dataset
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset"

IMAGES_PER_CLASS = 100

ds = load_dataset(
    "Project-AgML/BAU_insectV2_classification",
    split="train"
)

ds = ds.shuffle(seed=42)

class_mapping = {
    "aphids": "aphids",
    "armyworm": "caterpillars",
    "beetle": "beetles"
}

counts = {name: 0 for name in class_mapping.values()}

for name in counts:
    (DATASET_PATH / name).mkdir(
        parents=True, exist_ok=True
    )

for item in ds:
    label = ds.features["label"].int2str(item["label"])

    if label not in class_mapping:
        continue

    folder = class_mapping[label]

    if counts[folder] >= IMAGES_PER_CLASS:
        continue

    image = item["image"].convert("RGB")
    image = image.resize((224, 224))

    filename = f"{folder}_{counts[folder] + 1:03d}.jpg"

    image.save(DATASET_PATH / folder / filename)

    counts[folder] += 1

    if all(n >= IMAGES_PER_CLASS for n in counts.values()):
        break

print("\nDataset preparation completed!")

for name, count in counts.items():
    print(f"{name}: {count} images")

print(f"Total images: {sum(counts.values())}")