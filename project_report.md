# Project Report

## Project Title

Deep Learning-Based Pest Detection and Precision Spraying System

## Abstract

This project uses deep learning and computer vision
to classify agricultural pests from images and simulate
precision spraying decisions based on prediction confidence.

A Convolutional Neural Network (CNN) was trained using
500 agricultural images across five categories.
The model achieved 70.67% accuracy on 75 test images.

## Problem Statement

Traditional pesticide spraying may result in unnecessary
chemical usage, increased agricultural costs and
environmental damage.

This project explores an intelligent approach to pest
classification and confidence-based spraying decisions.

## Methodology

1. Agricultural image dataset collection.
2. Image resizing to 224 x 224 pixels.
3. Image normalization and preprocessing.
4. Training, validation and testing dataset splitting.
5. CNN model development and training.
6. Performance evaluation.
7. Pest image classification.
8. Precision spraying simulation.

## Dataset Distribution

- Aphids: 100 images
- Caterpillars: 100 images
- Whiteflies: 100 images
- Beetles: 100 images
- Healthy: 100 images

Total: 500 images

## Experimental Results

| Metric | Result |
|---|---:|
| Training Images | 350 |
| Validation Images | 75 |
| Testing Images | 75 |
| Test Accuracy | 70.67% |
| Weighted Precision | 74% |
| Weighted Recall | 71% |
| Weighted F1-Score | 69% |

## Performance Visualization

### Accuracy Graph

![Accuracy](results/model_accuracy.png)

### Loss Graph

![Loss](results/model_loss.png)

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

### Sample Prediction

![Prediction](results/pest_prediction.jpg)

## Precision Spraying Simulation

The system evaluates prediction confidence before
generating a simulated spraying decision.

Sample execution results:

| Input Image | Confidence | Sprayer Status |
|---|---:|---|
| Aphids | 52.70% | OFF |
| Healthy | 74.68% | OFF |

Both samples required manual review due to
low prediction confidence.

## Applications

- Smart agriculture research
- Agricultural pest classification
- Computer vision-based crop monitoring
- Precision farming decision-support prototypes

## Limitations

- Limited dataset size.
- Low recall for caterpillar classification.
- No physical spraying hardware integration.
- No spatial pest localization.
- Potential bias from different dataset sources.
- Independent field testing is required.

## Future Scope

- Larger and more diverse datasets.
- Transfer learning for improved accuracy.
- Real-time pest detection.
- ESP32 and IoT integration.
- Hardware-based spraying prototype.
- Real-world agricultural validation.

## Conclusion

The reconstructed project successfully demonstrates
CNN-based agricultural pest classification and
confidence-based precision spraying simulation.

The model achieved 70.67% test accuracy.
Further improvements and field validation are
required before practical agricultural deployment.

## Author

Peravali Harshitha