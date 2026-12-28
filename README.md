# Deep Learning-Based Pest Detection and Precision Spraying System

## Project Overview

This project focuses on agricultural pest classification using deep learning, computer vision and image processing techniques.

A Convolutional Neural Network (CNN) was developed to classify agricultural images into five categories. Based on the predicted class and confidence score, the system simulates precision spraying decisions to demonstrate how unnecessary pesticide application could be reduced.

This project is a reconstructed academic implementation with newly generated training and evaluation results.

## Objectives

- Identify agricultural pests from input images.
- Perform image preprocessing and data augmentation.
- Develop a CNN-based image classification model.
- Classify different categories of agricultural pests.
- Simulate confidence-based precision spraying decisions.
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
- Pillow

## Dataset Information

The dataset consists of 500 images distributed across five categories.

| Category | Number of Images |
|---|---:|
| Aphids | 100 |
| Caterpillars | 100 |
| Whiteflies | 100 |
| Beetles | 100 |
| Healthy | 100 |
| **Total** | **500** |

### Dataset Sources

- [BAU Insect V2 Classification](https://huggingface.co/datasets/Project-AgML/BAU_insectV2_classification)
- [Cassava Whitefly Detection](https://huggingface.co/datasets/Project-AgML/Cassava_whitefly_detection)
- [Plant Village Dataset](https://huggingface.co/datasets/EdManZoeTech/Plant-Village-Dataset)

Armyworm images were mapped to the caterpillar category. Whitefly images were prepared by cropping existing annotated bounding boxes.

Raw dataset images are not included in this repository. Dataset download scripts are provided for reproducibility.

### Dataset Split

| Dataset | Images | Percentage |
|---|---:|---:|
| Training | 350 | 70% |
| Validation | 75 | 15% |
| Testing | 75 | 15% |
| **Total** | **500** | **100%** |

## Image Preprocessing

- Image resizing to 224 x 224 pixels.
- RGB color conversion.
- Pixel normalization.
- Stratified dataset splitting.
- Training data augmentation.
- Class label encoding.

## Project Workflow

```text
Agricultural Image Dataset
          |
          v
Image Preprocessing
          |
          v
Training, Validation and Testing Split
          |
          v
CNN Model Training
          |
          v
Model Evaluation
          |
          v
Pest Classification
          |
          v
Confidence-Based Decision
          |
          v
Precision Spraying Simulation
```

## CNN Model Architecture

The classification model uses a Convolutional Neural Network with the following components:

- Input image size: 224 x 224 x 3
- Data augmentation layers
- Convolutional layers
- Max pooling layers
- Global average pooling
- Fully connected dense layer
- Dropout regularization
- Softmax output layer
- Adam optimizer
- Sparse categorical cross-entropy loss
- Early stopping

The trained model is saved in Keras format for image classification and spraying simulation.

## Model Performance

The reconstructed CNN model achieved a test accuracy of **70.67%** on a test dataset containing 75 images.

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 70.67% |
| Correct Predictions | 53/75 |
| Macro Average Precision | 0.74 |
| Macro Average Recall | 0.71 |
| Macro Average F1-Score | 0.69 |
| Weighted Average F1-Score | 0.69 |
| Number of Classes | 5 |

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Aphids | 0.50 | 0.67 | 0.57 | 15 |
| Caterpillars | 0.80 | 0.27 | 0.40 | 15 |
| Whiteflies | 1.00 | 0.80 | 0.89 | 15 |
| Beetles | 0.67 | 0.80 | 0.73 | 15 |
| Healthy | 0.75 | 1.00 | 0.86 | 15 |

## Model Evaluation Results

### Training and Validation Accuracy

![Model Accuracy](results/model_accuracy.png)

### Training and Validation Loss

![Model Loss](results/model_loss.png)

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

### Detailed Evaluation Files

- [Classification Report](results/classification_report.txt)
- [Spraying Simulation Log](results/spraying_log.json)

## Precision Spraying Simulation

The system uses the predicted class and confidence score to determine a simulated spraying decision.

| Prediction Condition | Simulated Action |
|---|---|
| Pest identified with sufficient confidence | Spraying recommendation |
| Healthy image identified with sufficient confidence | Sprayer OFF |
| Low prediction confidence | Manual review required |

### Observed Execution Results

| Input Image Category | Prediction Confidence | Action | Sprayer Status |
|---|---:|---|---|
| Aphids | 52.70% | Manual Review Required | OFF |
| Healthy | 74.68% | Manual Review Required | OFF |

The system avoids simulated spraying activation when prediction confidence is insufficient.

Prediction confidence represents the model's confidence for an individual image and is different from overall test accuracy.

These sample predictions were performed using images from the collected dataset and do not constitute independent field validation.

**Note:** This module is a software simulation only. No physical spraying equipment is connected or activated.

## Repository Structure

```text
Pest-Detection-Precision-Spraying/
|
|-- models/
|   |-- class_names.npy
|   |-- pest_detection_model.keras
|
|-- results/
|   |-- classification_report.txt
|   |-- confusion_matrix.png
|   |-- model_accuracy.png
|   |-- model_loss.png
|   |-- spraying_log.json
|
|-- .gitignore
|-- download_dataset.py
|-- download_remaining.py
|-- download_healthy.py
|-- preprocessing.py
|-- model_training.py
|-- pest_detection.py
|-- precision_spraying.py
|-- dataset_info.txt
|-- model_info.txt
|-- project_report.md
|-- requirements.txt
|-- README.md
```

## Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/harshithaperavali96-rgb/Pest-Detection-Precision-Spraying.git

cd Pest-Detection-Precision-Spraying
```

### Step 2: Install Required Libraries

```bash
pip install -r requirements.txt
pip install datasets pillow
```

### Step 3: Download the Dataset

```bash
python download_dataset.py
python download_remaining.py
python download_healthy.py
```

### Step 4: Perform Image Preprocessing

```bash
python preprocessing.py
```

### Step 5: Train the CNN Model

```bash
python model_training.py
```

### Step 6: Perform Pest Classification

```bash
python pest_detection.py "path/to/image.jpg"
```

Replace the example path with the actual input image path.

### Step 7: Run Precision Spraying Simulation

```bash
python precision_spraying.py "path/to/image.jpg"
```

The prediction image and simulation log can be generated locally in the results folder.

The sample prediction image is not distributed in this repository.

## Pretrained Model

The trained CNN model and class labels are available in the repository.

- [Trained CNN Model](models/pest_detection_model.keras)
- [Class Labels](models/class_names.npy)

Users can install the required dependencies and perform image classification using the pretrained model without downloading the training dataset or retraining the model.

## Key Features

- Five-category agricultural image classification.
- CNN-based deep learning implementation.
- Automated image preprocessing.
- Training and validation visualization.
- Confusion matrix and classification report generation.
- Confidence-based decision-making.
- Precision spraying simulation.
- Manual review for uncertain predictions.
- JSON-based simulation logging.
- Reusable trained model.
- Dataset download scripts for reproducibility.

## Applications

- Smart agriculture research.
- Agricultural pest monitoring.
- Crop health analysis.
- Precision farming demonstrations.
- AI-based agricultural decision support.
- Sustainable pesticide management research.

## Limitations

- Limited dataset size of 500 images.
- Lower recall for the caterpillar category.
- Potential bias from different dataset sources.
- Potential overlap between crops from the same source image.
- Image-level classification rather than spatial pest localization.
- No physical spraying hardware integration.
- Independent agricultural field validation is required.

The reported accuracy represents performance on the prepared academic test dataset and should not be interpreted as real-world field performance.

## Future Enhancements

- Expand the dataset with diverse agricultural images.
- Improve classification accuracy using transfer learning.
- Perform independent source-image-level dataset splitting.
- Implement real-time object detection using YOLO.
- Integrate ESP32 and IoT technologies.
- Develop a hardware-based spraying prototype.
- Conduct independent agricultural field testing.
- Develop a user-friendly monitoring dashboard.

## Project Documentation

- [Detailed Project Report](project_report.md)
- [Dataset Information](dataset_info.txt)
- [Model Information](model_info.txt)

## Conclusion

This project demonstrates the application of deep learning and computer vision to agricultural pest classification and confidence-based precision spraying simulation.

The reconstructed CNN model achieved 70.67% test accuracy across five image categories. The system successfully demonstrated image classification, model evaluation, confidence-based decisions and simulation logging.

Further improvements and independent field validation are required before practical agricultural deployment.

## Author

**Peravali Harshitha**

B.Tech - Electronics and Communication Engineering  
(Data Science Specialization)

GitHub: [harshithaperavali96-rgb](https://github.com/harshithaperavali96-rgb)
