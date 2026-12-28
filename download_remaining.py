from datasets import load_dataset
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
folder = BASE_DIR / "dataset" / "whiteflies"

folder.mkdir(parents=True, exist_ok=True)

ds = load_dataset(
    "Project-AgML/Cassava_whitefly_detection",
    split="train",
    streaming=True
)

count = 0

for item in ds:
    image = item["image"].convert("RGB")

    boxes = item["objects"]["bbox"]

    for x, y, w, h in boxes:
        if w <= 0 or h <= 0:
            continue

        crop = image.crop(
            (x, y, x + w, y + h)
        )

        crop = crop.resize((224, 224))

        count += 1

        crop.save(
            folder / f"whitefly_{count:03d}.jpg"
        )

        break

    if count >= 100:
        break

print(f"Whitefly images saved: {count}")