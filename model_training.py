
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

# Project configuration
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "processed_data"
MODEL_PATH = BASE_DIR / "models"
RESULTS_PATH = BASE_DIR / "results"

MODEL_PATH.mkdir(exist_ok=True)
RESULTS_PATH.mkdir(exist_ok=True)

tf.keras.utils.set_random_seed(42)

# Load preprocessed datasets
X_train = np.load(DATA_PATH / "X_train.npy")
y_train = np.load(DATA_PATH / "y_train.npy")

X_val = np.load(DATA_PATH / "X_val.npy")
y_val = np.load(DATA_PATH / "y_val.npy")

X_test = np.load(DATA_PATH / "X_test.npy")
y_test = np.load(DATA_PATH / "y_test.npy")

class_names = np.load(
    DATA_PATH / "class_names.npy"
).tolist()

# Data augmentation
data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomBrightness(
        0.1, value_range=(0.0, 1.0)
    )
])

# Build CNN model
model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),

    data_augmentation,

    layers.Conv2D(
        32, (3, 3), activation="relu"
    ),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(
        64, (3, 3), activation="relu"
    ),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(
        128, (3, 3), activation="relu"
    ),
    layers.MaxPooling2D((2, 2)),

    layers.GlobalAveragePooling2D(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),

    layers.Dense(
        len(class_names),
        activation="softmax"
    )
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Early stopping
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# Train CNN model
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=32,
    callbacks=[early_stopping]
)

# Evaluate model
test_loss, test_accuracy = model.evaluate(
    X_test, y_test
)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)

# Predict pest classes
predictions = model.predict(X_test)
y_pred = np.argmax(predictions, axis=1)

# Classification report
report = classification_report(
    y_test,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
)

print(report)

# Save classification report
with open(
    RESULTS_PATH / "classification_report.txt", "w"
) as file:
    file.write(f"Test Accuracy: {test_accuracy:.4f}\n")
    file.write(f"Test Loss: {test_loss:.4f}\n\n")
    file.write(report)

# Confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(len(class_names)))
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Pest Classification Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "confusion_matrix.png"
)
plt.close()

# Training and validation accuracy
plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("CNN Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "model_accuracy.png"
)
plt.close()

# Training and validation loss
plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CNN Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "model_loss.png"
)
plt.close()

# Save trained model
model.save(MODEL_PATH / "pest_detection_model.keras")

np.save(
    MODEL_PATH / "class_names.npy",
    np.array(class_names)
)

print("\nModel training completed.")
print("Model and evaluation results saved.")
