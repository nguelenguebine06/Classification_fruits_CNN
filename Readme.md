# Fruit Classification with CNN – Fruits-360

> An end-to-end Computer Vision project focused on multi-class fruit image classification using a Convolutional Neural Network (CNN) built from scratch with TensorFlow and Keras.

## 1. Project Overview

The objective of this project is to develop a reproducible deep learning pipeline capable of classifying fruit images into three semantic categories:

- **Apple**
- **Banana**
- **Cherry**

The project uses the Fruits-360 dataset, with images maintained at a resolution of **100 × 100 pixels**.

Unlike Transfer Learning approaches, the CNN architecture is designed and trained from scratch.

The project follows a progressive development process:

1. Exploratory Data Analysis (EDA).
2. Image preprocessing and segmentation.
3. Dataset preparation and validation.
4. CNN baseline development.
5. Color-space experimentation.
6. Data augmentation experiments.
7. Model evaluation and comparison.
8. Grad-CAM explainability.
9. Modularization and reproducibility.

## 2. Technical Environment

| Component | Configuration |
|---|---|
| Programming language | Python 3.12 |
| Deep Learning framework | TensorFlow 2.22.0 |
| Neural network API | Keras 3.16.0 |
| Computer Vision | OpenCV 5.1.0 |
| Data manipulation | Pandas, NumPy |
| Visualization | Matplotlib |
| Machine Learning utilities | Scikit-learn |
| Architecture | CNN from scratch |
| Image resolution | 100 × 100 |
| Number of classes | 3 |
| Dataset | Fruits-360 |

The project uses a local Python virtual environment (`.venv`).

## 3. Dataset Description

### 3.1. Dataset source

The project uses the `fruits-360_100x100` dataset.

Original dataset structure:

```text
fruits-360/
├── Training/
├── Test/
├── LICENSE
└── README.md
```

### 3.2. Selected classes

The original fruit varieties are grouped into three semantic categories.

| Class | Number of varieties |
|---|---:|
| Apple | 30 |
| Banana | 6 |
| Cherry | 16 |
| **Total** | **52** |

The objective is to classify the general fruit category rather than distinguish individual varieties.

### 3.3. Original dataset distribution

The selected dataset contains 37,167 images.

| Class | Original Training | Original Test |
|---|---:|---:|
| Apple | 16,571 | 5,506 |
| Banana | 2,141 | 719 |
| Cherry | 9,182 | 3,048 |
| **Total** | **27,894** | **9,273** |

### 3.4. Class imbalance

The dataset presents a significant class imbalance:

- Apple: approximately 59.4%.
- Banana: approximately 7.7%.
- Cherry: approximately 32.9%.

Banana is substantially underrepresented compared with Apple.

This imbalance is an important consideration when evaluating model performance. Accuracy alone may not adequately describe the model's ability to recognize each class.

## 4. Exploratory Data Analysis (EDA)

The EDA phase was conducted before developing the CNN architecture to understand the dataset's structure, image characteristics and visual variability.

### 4.1. Dataset exploration

The initial exploration covered:

- Identification of the dataset structure.
- Detection of the available fruit categories.
- Grouping of varieties into three semantic classes.
- Counting images in Training and Test.
- Analysis of class distribution.
- Verification of image dimensions and properties.

### 4.2. Visual inspection

OpenCV and Matplotlib were used to inspect representative images and visualize all 52 selected varieties.

The inspection highlighted:

- Significant intra-class variability.
- Similar visual characteristics between some different fruit categories.
- Important color variations within individual classes.
- A relatively uniform white background.
- Fruits that are generally isolated and clearly visible.

These observations confirmed that color alone is insufficient for reliable classification. The CNN needs to learn spatial, morphological, texture and color features.

### 4.3. Image properties

| Property | Observed value |
|---|---|
| Width | 100 pixels |
| Height | 100 pixels |
| Color channels | 3 |
| OpenCV color order | BGR |
| Data type | `uint8` |
| Pixel range | 0–255 |
| Expected image tensor | `(100, 100, 3)` |

### 4.4. RGB histogram analysis

RGB histograms were calculated to study the color distributions of the different fruit varieties.

Two representations were compared:

- Original images containing both fruit and background pixels.
- Segmented images containing the detected fruit regions.

The analysis showed that the white background has a significant influence on the original RGB distributions.

After background removal, the color distributions of fruit regions become more visible.

However, RGB histograms do not preserve spatial information, such as shape, texture or the arrangement of colors.

### 4.5. Background segmentation

An OpenCV-based segmentation method was developed to separate the fruit from the white background.

The method uses HSV thresholding and connected-component analysis.

Main parameters:

| Parameter | Value |
|---|---|
| Color space | HSV |
| Lower threshold | `[0, 0, 220]` |
| Upper threshold | `[180, 45, 255]` |
| Connectivity | 8 |
| Morphological operation | Closing |
| Kernel | Elliptical 3 × 3 |
| Component selection | Largest connected foreground component |

The segmentation was evaluated through:

- Foreground Pixel Ratio.
- White pixel ratio before segmentation.
- White pixel ratio after segmentation.
- Visual inspection of selected varieties.

The analysis highlighted some limitations, including residual background pixels, imperfect boundaries and partial removal of thin structures such as stems.

**Important:** Foreground Pixel Ratio is not a segmentation accuracy metric. No manually annotated ground-truth masks are available to calculate objective IoU or Dice scores.

### 4.6. EDA conclusion

The EDA established the visual and statistical characteristics of the dataset.

The main conclusions were:

1. The dataset contains significant class imbalance.
2. The 52 varieties exhibit considerable visual variability.
3. The white background influences RGB histogram distributions.
4. HSV-based segmentation can isolate useful foreground regions, but it has limitations.
5. CNNs are appropriate because they can learn both spatial and chromatic features.

## 5. Data Preparation

The data preparation phase transforms the original dataset into structured and reproducible subsets for model development.

### 5.1. Dataset manifest

A dataset manifest was generated to centralize the metadata associated with each image.

The manifest contains:

| Column | Description |
|---|---|
| `image_path` | Image path |
| `class_name` | Apple, Banana or Cherry |
| `variety_name` | Original fruit variety |
| `split` | Original dataset partition |

The original variety information is preserved for subsequent analysis.

### 5.2. Manifest validation

The validation process included:

- Required column verification.
- Missing value detection.
- Image path verification.
- Duplicate path detection.
- Expected class verification.
- Variety count verification.
- Original split verification.

All validation checks passed successfully.

### 5.3. Training, validation and test split

The original Training partition was divided into training and validation subsets using Scikit-learn.

Configuration:

| Parameter | Value |
|---|---|
| Training proportion | 80% |
| Validation proportion | 20% |
| Random state | 42 |
| Stratification | `class_name` |

The original Test partition was preserved without modification.

### 5.4. Final dataset distribution

| Dataset | Images | Proportion |
|---|---:|---:|
| Training | 22,315 | 60.05% |
| Validation | 5,579 | 15.01% |
| Test | 9,273 | 24.94% |
| **Total** | **37,167** | **100%** |

Distribution by class:

| Class | Training | Validation | Test |
|---|---:|---:|---:|
| Apple | 13,257 | 3,314 | 5,506 |
| Banana | 1,713 | 428 | 719 |
| Cherry | 7,345 | 1,837 | 3,048 |

### 5.5. Data leakage prevention

The official Test partition is kept separate from model training and validation.

The validation set is used for model selection and experimentation.

The Test set is reserved for independent evaluation.

The original variety metadata is also preserved to support more detailed analysis of model generalization.

## 6. Image Preprocessing and TensorFlow Pipeline

The project uses OpenCV for image loading and preprocessing.

The preprocessing pipeline includes:

1. Image loading with OpenCV.
2. Image decoding and validation.
3. Background segmentation.
4. Color-space conversion when required.
5. Image resizing and shape verification.
6. Pixel normalization.
7. TensorFlow dataset construction.

The images are converted into tensors compatible with the CNN input architecture.

Expected image shape:

```python
(100, 100, 3)
```

The TensorFlow data pipeline is designed to provide separate datasets for:

- Training.
- Validation.
- Testing.

The validation and test datasets remain unaugmented.

The test dataset contains 9,273 images and is preserved for independent evaluation.

## 7. CNN Development and Experiments

The project follows a progressive experimental approach, starting with a baseline model and then investigating alternative preprocessing and augmentation strategies.

### 7.1. Baseline CNN

A CNN architecture was developed from scratch using TensorFlow and Keras.

The baseline provides a reference point for evaluating the impact of subsequent experiments.

The baseline training pipeline includes:

- CNN model construction.
- Model compilation.
- Training callbacks.
- Model checkpointing.
- Training history recording.
- Model evaluation.

The best model checkpoint is saved locally.

### 7.2. HSV experiment

A second experiment investigates the use of HSV color representation.

The objective is to evaluate whether separating hue, saturation and value can provide useful information for fruit classification.

The HSV experiment follows the same general CNN architecture and training methodology as the baseline, allowing a more controlled comparison of the input representation.

### 7.3. Data augmentation experiments

Two augmentation configurations, E2 and E3, were developed.

The objective is to investigate the impact of geometric and photometric transformations on model robustness.

The augmentation implementation is centralized in the project rather than duplicated across individual training scripts.

The experiments include:

- Geometric augmentation.
- Photometric transformations.
- Background replacement.
- Separate E2 and E3 configurations.

The augmentation pipeline is applied to training data only.

Validation and test images remain unchanged to ensure that model evaluation is not influenced by artificial transformations.

The TensorFlow augmentation pipeline was also structured to avoid creating new layer variables repeatedly during graph execution.

### 7.4. Experiment tracking

Training histories and experiment outputs are generated locally.

The project records information such as:

- Training loss.
- Validation loss.
- Training metrics.
- Validation metrics.
- Model checkpoints.
- Experiment summaries.

These outputs support the comparison of the different training configurations.

**Note:** Numerical performance results are intentionally not reported here until the final comparative evaluation has been consolidated.

## 8. Model Evaluation and Explainability

The project includes dedicated modules for model evaluation and explainability.

### 8.1. Classification evaluation

The evaluation modules support:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Classification report.

Because of the class imbalance, per-class metrics are important for interpreting model performance.

### 8.2. Real-image evaluation

The project also includes an evaluation workflow for external real-world images.

This allows the model to be investigated beyond the original Fruits-360 dataset.

The objective is to study generalization under different image conditions, backgrounds and visual characteristics.

### 8.3. Grad-CAM explainability

Grad-CAM is integrated into the project to investigate the image regions that contribute to CNN predictions.

This provides a visual interpretation of model behavior and helps identify whether the network focuses on relevant fruit regions or potentially misleading background features.

## 9. Refactored Project Architecture

The project has been reorganized into a modular Python package.

The objective is to separate configuration, execution scripts and reusable machine learning components.

Current architecture:

```text
Classification_fruits_CNN/
│
├── config/
│   ├── __init__.py
│   ├── experiment.py
│   ├── paths.py
│   └── settings.py
│
├── scripts/
│   ├── prepare_dataset.py
│   ├── train_baseline.py
│   ├── train_hsv.py
│   ├── train_augmentation.py
│   ├── evaluate_models.py
│   └── evaluate_real_images.py
│
├── src/
│   └── fruit_cnn/
│       ├── __init__.py
│       │
│       ├── augmentation/
│       │   ├── __init__.py
│       │   └── transforms.py
│       │
│       ├── data/
│       │   ├── __init__.py
│       │   ├── augmentation_dataset.py
│       │   ├── dataset.py
│       │   └── manifest.py
│       │
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── evaluator.py
│       │   └── metrics.py
│       │
│       ├── explainability/
│       │   ├── __init__.py
│       │   └── gradcam.py
│       │
│       ├── models/
│       │   ├── __init__.py
│       │   └── cnn.py
│       │
│       ├── preprocessing/
│       │   ├── __init__.py
│       │   ├── color_space.py
│       │   ├── image.py
│       │   └── segmentation.py
│       │
│       ├── training/
│       │   ├── __init__.py
│       │   ├── callbacks.py
│       │   ├── compile.py
│       │   └── trainer.py
│       │
│       ├── utils/
│       │   ├── __init__.py
│       │   ├── reproducibility.py
│       │   └── visualization.py
│       │
│       └── visualization/
│           ├── __init__.py
│           └── augmentation.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

### 9.1. Architecture responsibilities

| Directory | Responsibility |
|---|---|
| `config/` | Centralized project and experiment configuration |
| `scripts/` | Executable entry points for the different workflows |
| `data/` | Dataset loading, manifest management and augmentation dataset construction |
| `models/` | CNN architecture definition |
| `preprocessing/` | Image loading, color-space conversion and segmentation |
| `augmentation/` | Geometric and photometric transformations |
| `training/` | Model compilation, callbacks and training orchestration |
| `evaluation/` | Model evaluation and classification metrics |
| `explainability/` | Grad-CAM implementation |
| `utils/` | Reproducibility and shared utilities |
| `visualization/` | Augmentation and experiment visualizations |

This modular structure improves code maintainability, reusability and separation of responsibilities.

## 10. Reproducibility and Repository Management

The project is organized to keep source code separate from generated data and experimental artifacts.

The following elements are excluded from Git:

- Original dataset.
- Generated dataset manifests and split data.
- Trained models and checkpoints.
- Training histories and prediction files.
- Experimental results.
- Generated visualizations.
- Python cache files.
- Virtual environments.

The `.gitignore` file ensures that the repository primarily contains source code and configuration.

The dataset and generated artifacts remain available locally and are not included in the source repository.

## 11. Current Project Status

| Component | Status |
|---|---|
| Project definition | Completed |
| Dataset selection | Completed |
| Three-class selection | Completed |
| Exploratory Data Analysis | Completed |
| Class distribution analysis | Completed |
| Visual inspection of 52 varieties | Completed |
| RGB histogram analysis | Completed |
| Background segmentation analysis | Completed |
| Dataset manifest generation | Completed |
| Manifest validation | Completed |
| Stratified train/validation split | Completed |
| Test partition preservation | Completed |
| OpenCV image preprocessing | Implemented |
| TensorFlow input pipeline | Implemented |
| Baseline CNN | Trained |
| HSV experiment | Trained |
| E2 and E3 augmentation experiments | Executed |
| Evaluation modules | Implemented |
| Grad-CAM module | Implemented |
| Modular project architecture | Completed |
| Git repository refactoring | Completed |

## 12. Next Development Steps

The next development stages are focused on consolidating the experimental results and improving the final model.

1. Complete the comparative visualization of E2 and E3 augmentation.
2. Consolidate the baseline, HSV, E2 and E3 evaluation results.
3. Compare models using consistent classification metrics.
4. Analyze confusion matrices and per-class performance.
5. Investigate model generalization on external real-world images.
6. Review Grad-CAM outputs to understand model decisions.
7. Select and document the final model.
8. Improve the final project documentation.

## 13. Repository

GitHub repository:

[Classification_fruits_CNN](https://github.com/nguelenguebine06/Classification_fruits_CNN)

---

**Project objective:** Build a reproducible, modular and well-documented CNN classification pipeline, from exploratory data analysis to model evaluation and explainability.