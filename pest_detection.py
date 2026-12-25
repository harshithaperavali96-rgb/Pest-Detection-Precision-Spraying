
import cv2
import numpy as np
import tensorflow as tf
import argparse

from pathlib import Path

# Project configuration
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models"
RESULTS_PATH = BASE_DIR / "results"

IMAGE_SIZE = 224
CONFIDENCE_THRESHOLD = 0.80

# Load trained CNN model
def load_model():

    model = tf.keras.models.load_model(
        MODEL_PATH / "pest_detection_model.keras"
    )

    class_names = np.load(
        MODEL_PATH / "class_names.npy"
    ).tolist()

    return model, class_names


# Image preprocessing
def preprocess_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Unable to read input image.")

    rgb_image = cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )

    resized_image = cv2.resize(
        rgb_image, (IMAGE_SIZE, IMAGE_SIZE)
    )

    normalized_image = (
        resized_image.astype(np.float32) / 255.0
    )

    input_image = np.expand_dims(
        normalized_image, axis=0
    )

    return image, input_image


# Pest classification
def detect_pest(image_path):

    model, class_names = load_model()

    original_image, input_image = preprocess_image(
        image_path
    )

    predictions = model.predict(
        input_image, verbose=0
    )[0]

    class_index = int(np.argmax(predictions))

    predicted_class = class_names[class_index]
    confidence = float(predictions[class_index])

    print("\nPEST DETECTION RESULTS")
    print("-------------------------")
    print("Predicted Class:", predicted_class)
    print(f"Confidence: {confidence * 100:.2f}%")

    if confidence < CONFIDENCE_THRESHOLD:
        status = "Uncertain - Manual Review Required"
        color = (0, 165, 255)

    elif predicted_class == "healthy":
        status = "Healthy Crop Prediction"
        color = (0, 255, 0)

    else:
        status = "Pest Class Predicted"
        color = (0, 0, 255)

    print("Status:", status)

    # Display classification result on image
    label = (
        f"{predicted_class}: "
        f"{confidence * 100:.2f}%"
    )

    cv2.putText(
        original_image,
        label,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

    # Save output image
    RESULTS_PATH.mkdir(exist_ok=True)

    output_path = RESULTS_PATH / "pest_prediction.jpg"

    cv2.imwrite(
        str(output_path), original_image
    )

    print("Output saved to:", output_path)

    return predicted_class, confidence


# Main program
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Agricultural Pest Classification"
    )

    parser.add_argument(
        "image",
        help="Path to input agricultural image"
    )

    args = parser.parse_args()

    detect_pest(args.image)
