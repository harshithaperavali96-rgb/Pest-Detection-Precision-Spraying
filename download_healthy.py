from datasets import load_dataset
from pathlib import Path

folder = Path(__file__).resolve().parent / "dataset" / "healthy"
folder.mkdir(parents=True, exist_ok=True)

ds = load_dataset(
    "EdManZoeTech/Plant-Village-Dataset",
    "default",
    split="train",
    streaming=True
)

labels = ds.features["label"].names
count = 0

for row in ds:
    label = labels[row["label"]]

    if label.lower().endswith("___healthy"):
        image = row["image"].convert("RGB")
        image.save(folder / f"healthy_{count + 1}.jpg")
        count += 1

        if count >= 100:
            break

print(f"Healthy images saved: {count}")