
import cv2
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

# Project configuration
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset"
OUTPUT_PATH = BASE_DIR / "processed_data"

IMAGE_SIZE = 224
RANDOM_STATE = 42

CLASS_NAMES = [
    "aphids",
    "caterpillars",
    "whiteflies",
    "beetles",
    "healthy"
]

images = []
labels = []

# Load and preprocess images
for label, class_name in enumerate(CLASS_NAMES):

    class_path = DATASET_PATH / class_name

    if not class_path.exists():
        raise FileNotFoundError(
            f"Missing dataset folder: {class_path}"
        )

    for image_path in class_path.iterdir():

        if image_path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png"
        ]:
            continue

        image = cv2.imread(str(image_path))

        # Skip invalid images
        if image is None:
            print("Invalid image:", image_path)
            continue

        # Convert BGR to RGB
        image = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        # Resize image
        image = cv2.resize(
            image, (IMAGE_SIZE, IMAGE_SIZE)
        )

        # Normalize pixel values
        image = image.astype(np.float32) / 255.0

        images.append(image)
        labels.append(label)

# Convert to NumPy arrays
X = np.array(images, dtype=np.float32)
y = np.array(labels, dtype=np.int32)

if len(X) == 0:
    raise ValueError("No valid images found.")

print("Total images:", len(X))
print("Image shape:", X.shape)

# Display class distribution
for index, class_name in enumerate(CLASS_NAMES):
    count = np.sum(y == index)
    print(class_name, ":", count)

    if count < 10:
        raise ValueError(
            f"Insufficient images for {class_name}"
        )

# Split into 70% training and 30% temporary data
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

# Split temporary data into validation and testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

# Create output directory
OUTPUT_PATH.mkdir(exist_ok=True)

# Save processed datasets
np.save(OUTPUT_PATH / "X_train.npy", X_train)
np.save(OUTPUT_PATH / "y_train.npy", y_train)

np.save(OUTPUT_PATH / "X_val.npy", X_val)
np.save(OUTPUT_PATH / "y_val.npy", y_val)

np.save(OUTPUT_PATH / "X_test.npy", X_test)
np.save(OUTPUT_PATH / "y_test.npy", y_test)

np.save(
    OUTPUT_PATH / "class_names.npy",
    np.array(CLASS_NAMES)
)

# Display dataset split
print("\nDataset Split:")
print("Training images:", len(X_train))
print("Validation images:", len(X_val))
print("Testing images:", len(X_test))

print("\nImage preprocessing completed.")
print("Processed datasets saved successfully.")
