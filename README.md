# Deep Learning-Based Pest Detection and Precision Spraying System

## Project Overview

A deep learning-based agricultural pest classification
system using Convolutional Neural Networks (CNN),
computer vision and image processing techniques.

The system classifies agricultural images and simulates
precision spraying decisions based on prediction confidence.

## Objectives

- Identify agricultural pests from crop images.
- Perform image preprocessing and data augmentation.
- Develop a CNN-based image classification model.
- Evaluate model performance using classification metrics.
- Simulate confidence-based precision spraying.
- Support intelligent and sustainable farming practices.

## Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn
- Hugging Face Datasets

## Dataset

The dataset contains 500 images across five categories.

| Category | Images |
|---|---:|
| Aphids | 100 |
| Caterpillars | 100 |
| Whiteflies | 100 |
| Beetles | 100 |
| Healthy | 100 |
| Total | 500 |

## Dataset Split

| Dataset | Images | Percentage |
|---|---:|---:|
| Training | 350 | 70% |
| Validation | 75 | 15% |
| Testing | 75 | 15% |

## Project Workflow

1. Image dataset collection
2. Image resizing and normalization
3. Dataset splitting
4. Data augmentation
5. CNN model training
6. Model evaluation
7. Pest classification
8. Precision spraying simulation

## Model Performance

The trained CNN achieved the following results
on the 75-image test dataset.

| Metric | Result |
|---|---:|
| Test Accuracy | 70.67% |
| Weighted Precision | 74% |
| Weighted Recall | 71% |
| Weighted F1-Score | 69% |

## Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Aphids | 0.50 | 0.67 | 0.57 |
| Caterpillars | 0.80 | 0.27 | 0.40 |
| Whiteflies | 1.00 | 0.80 | 0.89 |
| Beetles | 0.67 | 0.80 | 0.73 |
| Healthy | 0.75 | 1.00 | 0.86 |

## Model Accuracy

![Model Accuracy](results/model_accuracy.png)

## Model Loss

![Model Loss](results/model_loss.png)

## Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

## Sample Prediction

![Sample Prediction](results/pest_prediction.jpg)

## Precision Spraying Simulation

The system simulates spraying decisions based on
the predicted class and confidence score.

Low-confidence predictions require manual review,
and the simulated sprayer remains OFF.

During sample execution:

- Aphid image prediction confidence: 52.70%
- Healthy input image prediction confidence: 74.68%
- Action: Manual review required
- Simulated sprayer status: OFF

No physical spraying equipment is activated.

## Saved Model

- models/pest_detection_model.keras
- models/class_names.npy

## Installation

Install the required dependencies:

    pip install -r requirements.txt

## Execution

Perform image preprocessing:

    python preprocessing.py

Train the CNN model:

    python model_training.py

Classify an input image:

    python pest_detection.py path/to/image.jpg

Run precision spraying simulation:

    python precision_spraying.py path/to/image.jpg

## Limitations

- The model was trained using a limited dataset.
- Caterpillar classification requires improvement.
- Predictions may vary under real agricultural conditions.
- The system performs image classification rather
  than spatial pest localization.
- Spraying functionality is software-based simulation.
- Independent field validation is required.

## Future Enhancements

- Expand the agricultural image dataset.
- Improve classification accuracy using transfer learning.
- Implement real-time pest detection and localization.
- Integrate IoT-based monitoring.
- Explore ESP32-based hardware integration.
- Conduct real-world agricultural testing.

## Conclusion

The project demonstrates the application of deep
learning and computer vision to agricultural pest
classification and simulated precision spraying.

The reconstructed implementation achieved 70.67%
test accuracy and successfully demonstrated
confidence-based spraying decisions.

## Author

Peravali Harshitha