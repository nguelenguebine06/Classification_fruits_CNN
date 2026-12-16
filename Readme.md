# Fruit Classification with CNN – Fruits-360

> Development of a multi-class fruit image classification model using a Convolutional Neural Network (CNN) built from scratch with TensorFlow and Keras. The project also investigates model generalization through real-world image testing and explainability techniques such as Grad-CAM.

## 1. Project Overview

The objective of this project is to develop a deep learning model capable of classifying fruit images into three categories:

- Apple
- Banana
- Cherry

The project uses the Fruits-360 dataset with images maintained at a resolution of **100 × 100 pixels**.

Unlike Transfer Learning approaches, the CNN architecture is designed and trained entirely from scratch.

Beyond achieving high classification performance on the original dataset, the project investigates the model's ability to generalize to real-world images captured under different conditions.

## 2. Technical Environment

| Component | Configuration |
|---|---|
| Programming language | Python 3.12 |
| Deep Learning framework | TensorFlow 2.22.0 / Keras |
| Computer Vision library | OpenCV |
| Machine Learning approach | CNN from scratch |
| Image resolution | 100 × 100 pixels |
| Number of classes | 3 |
| Dataset | Fruits-360 |
| Data pipeline | TensorFlow `tf.data` |
| Training environment | Local CPU |

## 3. Dataset

The project uses the `fruits-360_100x100` dataset.

Original dataset structure:

```text
fruits-360/
├── Training/
├── Test/
├── LICENSE
└── README.md
```

### Selected classes

Multiple fruit varieties are grouped into three semantic categories:

- **Apple:** 30 varieties.
- **Banana:** 6 varieties.
- **Cherry:** 16 varieties.

A total of **52 varieties** are included in the classification task.

### Dataset distribution

The validated dataset manifest contains 37,167 images.

| Class | Original Training | Official Test |
|---|---:|---:|
| Apple | 16,571 | 5,506 |
| Banana | 2,141 | 719 |
| Cherry | 9,182 | 3,048 |
| **Total** | **27,894** | **9,273** |

The original Training partition is subsequently divided into Training and Validation subsets.

## 4. Exploratory Data Analysis (EDA)

The initial dataset exploration focused on:

- Identifying the dataset structure.
- Detecting available fruit categories.
- Grouping varieties into three main classes.
- Counting images in Training and Test.
- Analyzing class distribution.
- Inspecting image properties and visual characteristics.
- Studying RGB histograms and background influence.
- Experimenting with image segmentation using OpenCV.

### 4.1 Class Imbalance

The dataset presents a significant class imbalance:

| Class | Approximate proportion |
|---|---:|
| Apple | 59.4% |
| Banana | 7.7% |
| Cherry | 32.9% |

Banana is substantially underrepresented compared with Apple.

This imbalance is an important consideration during model development. Data augmentation and class weighting remain potential strategies for future experiments.

### 4.2 Visual Data Inspection

Representative images were inspected using OpenCV and Matplotlib.

The observations highlighted:

- **Apple:** rounded shapes with variations in color, size and surface texture.
- **Banana:** elongated shapes with variations in orientation, curvature and color.
- **Cherry:** predominantly rounded shapes with colors ranging from red and dark red to yellow.

All inspected images have:

- Resolution: 100 × 100 pixels.
- Three color channels.
- Data type: `uint8`.
- Pixel range: 0–255.

The images are loaded using OpenCV, which reads them in BGR format, and converted to RGB when required for visualization.

### 4.3 Global Variety Visualization

A global inspection was performed by selecting one image from each variety folder.

| Class | Number of varieties |
|---|---:|
| Apple | 30 |
| Banana | 6 |
| Cherry | 16 |
| **Total** | **52** |

The analysis highlighted:

1. Significant intra-class variability.
2. Visual similarities between different fruit categories.
3. Important color variations within the same semantic class.
4. The limitations of relying exclusively on color for classification.

These findings support the use of CNNs to automatically learn combinations of morphological, spatial, texture and color features.

### 4.4 RGB Histogram Analysis and Background Segmentation

A comparative RGB histogram analysis was conducted to investigate the influence of the white background.

Two representations were compared:

- Original images containing fruit and background pixels.
- Segmented images containing pixels selected by a foreground mask.

The segmentation approach used:

| Parameter | Value |
|---|---|
| Color space | HSV |
| Lower threshold | `[0, 0, 220]` |
| Upper threshold | `[180, 45, 255]` |
| Connectivity | 8 |
| Morphological operation | Closing |
| Kernel | Elliptical 3 × 3 |
| Component selection | Largest connected foreground component |

The process identifies potential white background pixels, detects components connected to image borders and generates a foreground mask.

RGB histograms were then calculated using the original images and the segmented regions.

The main observations were:

- Background pixels significantly influence global RGB histograms.
- Removing background pixels makes fruit color distributions more visible.
- Considerable chromatic variability exists between varieties.
- Some varieties have similar global color distributions.

Histogram analysis does not preserve spatial information, such as fruit shape or the spatial arrangement of colors.

### 4.5 Quantitative Segmentation Analysis

Additional experiments investigated segmentation behavior using:

- Foreground pixel ratio.
- White pixel ratio before segmentation.
- White pixel ratio after segmentation.
- Visual inspection of segmentation masks.

These measurements helped identify limitations such as:

- Residual background pixels.
- Imperfect boundaries.
- Partial removal of thin structures, particularly stems.

Foreground Pixel Ratio is a measurement of the proportion of pixels retained by the segmentation process. It is not a segmentation accuracy metric.

No manually annotated reference masks were available to calculate objective IoU or Dice scores.

### 4.6 EDA Conclusion

The EDA established a statistical and visual understanding of the Fruits-360 dataset.

It confirmed the importance of background pixels in global color analysis and highlighted the limitations of HSV-based segmentation.

The segmentation experiments were useful for understanding image characteristics but were not incorporated into the baseline CNN preprocessing pipeline.

The baseline model therefore uses the original images without this experimental background-removal operation.

## 5. Data Preparation

This phase establishes a structured and reproducible dataset for CNN training.

### 5.1 Dataset Manifest Generation

A dataset manifest was created using:

`11_create_dataset_manifest.py`

Output:

`data/dataset_manifest.csv`

Each record contains:

| Column | Description |
|---|---|
| `image_path` | Image path |
| `class_name` | Main classification label |
| `variety_name` | Original fruit variety |
| `split` | Original dataset partition |

The original variety information is preserved while the classification task is restricted to three main classes.

### 5.2 Dataset Manifest Validation

The manifest was validated using:

`12_validate_dataset_manifest.py`

The validation process included:

- Verification of required columns.
- Detection of missing values.
- Verification of image paths.
- Detection of duplicate image paths.
- Verification of the three expected classes.
- Verification of original Training and Test partitions.
- Verification of the number of varieties per class.

**Result:** All validation checks passed successfully.

### 5.3 Training, Validation and Test Split

The original Training partition was divided into Training and Validation subsets using Scikit-learn's `train_test_split`.

Configuration:

- Training proportion: 80%.
- Validation proportion: 20%.
- Random state: 42.
- Stratification: `class_name`.

The official Test partition was preserved without modification.

Output:

`data/dataset_manifest_split.csv`

Final distribution:

| Dataset | Images | Proportion |
|---|---:|---:|
| Training | 22,315 | 60.05% |
| Validation | 5,579 | 15.01% |
| Test | 9,273 | 24.94% |
| **Total** | **37,167** | **100%** |

Class distribution:

| Class | Training | Validation | Test |
|---|---:|---:|---:|
| Apple | 13,257 | 3,314 | 5,506 |
| Banana | 1,713 | 428 | 719 |
| Cherry | 7,345 | 1,837 | 3,048 |

The split is stratified by class, not by variety. Consequently, the same varieties may appear in Training and Validation.

The official Test partition remains separate for final evaluation.

## 6. Image Preprocessing and TensorFlow Pipeline

The preprocessing pipeline was developed using OpenCV and TensorFlow.

### 6.1 Image Loading

Images are loaded using `cv2.imread()`.

The original BGR representation is converted into RGB:

```python
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
```

### 6.2 Image Resizing

Images are resized to the model input dimensions:

```python
image = cv2.resize(image, (100, 100))
```

This also allows real-world images with different resolutions to be processed by the same model pipeline.

### 6.3 Normalization

Images are converted to `float32` and normalized to the range [0, 1]:

```python
image = image.astype(np.float32)
image /= 255.0
```

Mathematically:

\[
I_{\text{normalized}} = \frac{I_{\text{original}}}{255}
\]

### 6.4 TensorFlow Dataset Pipeline

The pipeline was implemented in:

`16_build_tf_data_pipeline.py`

It uses:

- `tf.numpy_function` to integrate the OpenCV loading and preprocessing function.
- Tensor shape definition: `(100, 100, 3)`.
- Integer labels using `int32`.
- Batch size: 32.
- Training dataset shuffling.
- Prefetching to prepare batches for model execution.

The pipeline was tested successfully before model training.

**Important:** Data augmentation has not yet been incorporated into the baseline preprocessing pipeline. It will be investigated during subsequent training experiments.

## 7. CNN Architecture

The baseline model was implemented from scratch using TensorFlow/Keras.

Script:

`17_build_baseline_cnn.py`

### 7.1 Architecture

The model consists of three convolutional blocks followed by a fully connected classification head.

| Layer | Configuration | Output shape |
|---|---|---|
| Input | 100 × 100 × 3 | `(100, 100, 3)` |
| Conv2D | 32 filters, 3 × 3, ReLU | `(100, 100, 32)` |
| MaxPooling2D | 2 × 2 | `(50, 50, 32)` |
| Conv2D | 64 filters, 3 × 3, ReLU | `(50, 50, 64)` |
| MaxPooling2D | 2 × 2 | `(25, 25, 64)` |
| Conv2D | 128 filters, 3 × 3, ReLU | `(25, 25, 128)` |
| MaxPooling2D | 2 × 2 | `(12, 12, 128)` |
| Flatten | — | `(18,432)` |
| Dense | 128 neurons, ReLU | `(128)` |
| Output | 3 neurons, Softmax | `(3)` |

### 7.2 Model Parameters

Total trainable parameters:

**2,453,059**

The Dense layer contains 2,359,424 parameters, representing approximately 96.2% of the model's total parameters.

This indicates that most model parameters are concentrated in the fully connected classification head.

## 8. Model Compilation and Training

### 8.1 Compilation

Script:

`18_compile_baseline_cnn.py`

Configuration:

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | SparseCategoricalCrossentropy |
| Evaluation metric | Accuracy |

### 8.2 Training Configuration

Script:

`19_train_baseline_cnn.py`

| Parameter | Value |
|---|---|
| Maximum epochs | 30 |
| Batch size | 32 |
| Early stopping | Enabled |
| Early stopping monitor | `val_loss` |
| Patience | 5 |
| Restore best weights | True |
| Model checkpoint | `models/baseline_best.keras` |

The model was trained locally on the CPU.

### 8.3 Training Results

Training completed in approximately **156.86 minutes (2 hours and 37 minutes)**.

The model reached:

- Training accuracy: 100%.
- Validation accuracy: 100%.
- Validation loss: close to zero.

The best model checkpoint was saved successfully.

These results demonstrate excellent performance on the available Training and Validation distributions. However, they do not independently establish generalization to new varieties or real-world environments.

## 9. Model Evaluation

The baseline model was evaluated using the official Test partition.

Script:

`20_evaluate_baseline_cnn.py`

### 9.1 Test Performance

<PRIVATE_PLACEHOLDER>

| Metric | Result |
|---|---:|
| Test images | 9,273 |
| Correct predictions | 9,270 |
| Incorrect predictions | 3 |
| Test accuracy | **99.9676%** |

### 9.2 Confusion Matrix

```text
                Predicted
              Apple  Banana  Cherry

Actual Apple   5506      0       0
Actual Banana     0    716       3
Actual Cherry     0      0    3048
```

All three classification errors correspond to Banana images incorrectly classified as Cherry.

No Apple or Cherry images were misclassified in this evaluation.

![Baseline confusion matrix](graphiques/baseline_test_confusion_matrix.png)

### 9.3 Evaluation Outputs

The following results were saved:

```text
models/
├── baseline_test_classification_report.csv
├── baseline_test_confusion_matrix.csv
└── baseline_test_metrics.txt
```

The training history was also saved:

`models/baseline_training_history.csv`

### 9.4 Evaluation Considerations

The official Test partition was kept separate from the Training and Validation subsets.

However, the split was performed at the class level rather than the variety level. Consequently, the model may have encountered the same fruit varieties during training and testing.

The very high test accuracy should therefore be interpreted in the context of the dataset's controlled acquisition conditions.

Further experiments are required to assess generalization to real-world images.

## 10. Real-World Image Testing

After obtaining excellent results on the official Test partition, the model was evaluated using five photographs of real apples.

The objective was to investigate whether the model could generalize beyond the controlled visual environment of Fruits-360.

### 10.1 Test Configuration

The five photographs were originally captured at a resolution of 1600 × 1200 pixels.

They were processed using the same preprocessing function used by the TensorFlow pipeline.

The model was loaded from:

`models/baseline_best.keras`

### 10.2 Prediction Results

| Image | Expected class | Predicted class |
|---|---|---|
| test_pomme1.JPG | Apple | Banana |
| test_pomme2.JPG | Apple | Banana |
| test_pomme3.JPG | Apple | Banana |
| test_pomme4.JPG | Apple | Banana |
| test_pomme5.JPG | Apple | Banana |

All five real apples were incorrectly classified as Banana.

Banana scores:

| Image | Banana score |
|---|---:|
| test_pomme1.JPG | 99.8590% |
| test_pomme2.JPG | 99.9990% |
| test_pomme3.JPG | 100.0000% |
| test_pomme4.JPG | 99.9997% |
| test_pomme5.JPG | 100.0000% |

These Softmax scores represent the model's output confidence distribution. They should not be interpreted as calibrated probabilities or proof that the prediction is correct.

### 10.3 First Findings

This experiment revealed a major difference between benchmark performance and real-world performance.

The model achieves 99.9676% accuracy on the official Test dataset but fails on all five real apple photographs.

This indicates a serious generalization problem.

Potential factors include:

- Differences in acquisition conditions.
- Background and environmental differences.
- Image composition and object positioning.
- Lighting and color distribution.
- Differences between Fruits-360 images and real-world photographs.

The results suggest a possible domain shift between the training dataset and real-world images.

## 11. Domain Shift Investigation

Following the real-world classification failure, several experiments were conducted to investigate potential causes.

The main objective is to understand whether the model relies on the fruit itself or on contextual information such as the background.

### 11.1 Preprocessed Image Inspection

Script:

`22_visualize_real_preprocessed_images.py`

The five real images were visualized after preprocessing.

The inspection confirmed that:

- The images were successfully loaded.
- The RGB conversion was applied.
- The images were resized to 100 × 100 pixels.
- The fruit remained visible after preprocessing.

This ruled out a basic image-loading failure.

### 11.2 Resize Method Comparison

Script:

`23_compare_resize_methods.py`

Two resizing strategies were compared:

1. Direct resizing to 100 × 100 pixels.
2. Aspect-ratio-preserving resizing with padding (letterboxing).

The objective was to determine whether image deformation was responsible for the classification errors.

The five images remained classified as Banana with both methods.

Therefore, resizing alone does not explain the observed classification failure.

### 11.3 RGB Distribution Comparison

Script:

`24_compare_rgb_distributions.py`

RGB distributions were compared between:

- Apple images from the Fruits-360 Training dataset.
- The five real apple photographs.

The analysis highlighted important differences in global RGB distributions.

For example:

- Fruits-360 Apple images contained approximately 30.98% near-white pixels.
- Real photographs contained approximately 0% near-white pixels according to the selected threshold.

This observation suggests that the image backgrounds differ substantially.

However, global RGB histograms combine fruit and background pixels. They cannot establish whether the model relies on background information.

### 11.4 Foreground and Background Investigation

Script:

`25_compare_foreground_background.py`

HSV-based segmentation was tested to separate foreground and background regions.

The initial segmentation method worked reasonably well on selected Fruits-360 images but did not correctly identify the background in real photographs.

The white-background threshold was too restrictive for the real photographs.

### 11.5 HSV Analysis of Real Images

Script:

`26_analyze_real_images_hsv.py`

The HSV distributions of the real photographs were examined.

The analysis showed that the existing white-background threshold detected almost no pixels in the real images.

The selected threshold was therefore not suitable for the different background conditions.

### 11.6 Border and Central Region Analysis

Script:

`27_analyze_border_hsv.py`

The images were divided into:

- Border regions.
- Central regions.

HSV statistics were compared to investigate whether the border regions could provide information about background characteristics.

The analysis showed partial differences in saturation and value distributions, but significant overlap remained.

These regions are only spatial proxies. They are not manually annotated foreground and background masks.

### 11.7 Domain Shift Investigation: Conclusion

The experiments confirmed that the real photographs differ considerably from the controlled Fruits-360 images.

However, the available RGB and HSV analyses do not prove that the model uses background information to classify the fruit.

The main investigation therefore moves towards model explainability.

## 12. Grad-CAM Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) was introduced to investigate the regions contributing to the model's predictions.

The objective is to visualize which image regions influence the predicted class score.

### 12.1 Model Layer Inspection

The model's layers and output dimensions were inspected using:

`inspect_model_layers.py`

The final convolutional layer selected for Grad-CAM is:

`conv2d_3`

Its output shape is:

`(None, 25, 25, 128)`

This layer was selected instead of the final pooling layer to preserve higher spatial resolution in the activation map.

### 12.2 First Grad-CAM Experiment

Script:

`28_gradcam_real_image.py`

The first Grad-CAM visualization was generated for:

`image_test/test_pomme1.JPG`

The model's prediction was:

- Actual class: Apple.
- Predicted class: Banana.
- Banana score: 99.8590%.

The Grad-CAM heatmap was generated for the predicted class, Banana.

![Grad-CAM – Real Apple Image](graphiques/gradcam_test_pomme1.png)

### 12.3 Initial Observations

The first visualization shows:

- Relatively weak activation in several central regions of the apple.
- Stronger activations in certain peripheral regions.
- Particularly visible activation around the lower horizontal region of the image.

These observations raise the possibility that the model is using contextual or environmental features instead of relying sufficiently on the fruit's visual characteristics.

However, Grad-CAM only provides a visualization of regions contributing to the selected class score.

It does not establish causal dependence on the background.

### 12.4 Next Explainability Experiments

The next experiments will focus on:

1. Generating Grad-CAM visualizations for the remaining four real apple photographs.
2. Comparing activation patterns across the five images.
3. Identifying whether the model repeatedly focuses on background regions.
4. Designing controlled tests to investigate the influence of the fruit and background separately.

The objective is to validate or reject the background-dependence hypothesis before modifying the model.

## 13. Project Structure

The project structure has evolved throughout development.

```text
Classification_fruits_CNN/
│
├── fruits-360_100x100/          # Original dataset (not versioned)
│
├── data/                        # Generated manifests and splits (not versioned)
│
├── graphiques/
│   ├── baseline_test_confusion_matrix.png
│   ├── border_central_hsv_histograms.png
│   ├── border_central_regions.png
│   ├── foreground_background_masks.png
│   ├── gradcam_test_pomme1.png
│   ├── real_images_hsv_distributions.png
│   ├── real_images_preprocessed.png
│   ├── rgb_distribution_comparison.png
│   └── segmentation_masks/
│
├── models/
│   ├── baseline_best.keras        # Trained model (not versioned)
│   ├── baseline_test_classification_report.csv
│   ├── baseline_test_confusion_matrix.csv
│   ├── baseline_test_metrics.txt
│   ├── baseline_training_history.csv
│   ├── border_central_hsv_statistics.csv
│   ├── foreground_background_statistics.csv
│   ├── real_images_hsv_statistics.csv
│   ├── real_images_predictions.csv
│   ├── resize_comparison.csv
│   └── rgb_distribution_statistics.csv
│
├── image_test/                   # Real photographs (not versioned)
│
├── 01_explore_dataset.py
├── 02_class_distribution.py
├── 03_visualize_samples.py
├── 04_variety_histograms.py
├── 05_test_background_segmentation.py
├── 06_compare_rgb_histograms.py
├── 07_histograms_no_background.py
├── 08_evaluate_segmentation.py
├── 09_inspect_segmentation.py
├── 10_inspect_segmentation_apple7.py
├── 11_create_dataset_manifest.py
├── 12_validate_dataset_manifest.py
├── 13_split_dataset.py
├── 14_test_image_loading.py
├── 15_test_image_normalization.py
├── 16_build_tf_data_pipeline.py
├── 17_build_baseline_cnn.py
├── 18_compile_baseline_cnn.py
├── 19_train_baseline_cnn.py
├── 20_evaluate_baseline_cnn.py
├── 21_test_real_images.py
├── 22_visualize_real_preprocessed_images.py
├── 23_compare_resize_methods.py
├── 24_compare_rgb_distributions.py
├── 25_compare_foreground_background.py
├── 26_analyze_real_images_hsv.py
├── 27_analyze_border_hsv.py
├── 28_gradcam_real_image.py
├── inspect_model_layers.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## 14. Current Project Status

| Stage | Status |
|---|---|
| Project definition | Completed |
| Dataset selection | Completed |
| Selection of three classes | Completed |
| Exploratory Data Analysis | Completed |
| RGB histogram analysis | Completed |
| Background segmentation experiments | Completed |
| Dataset manifest generation | Completed |
| Manifest validation | Completed |
| Training / Validation / Test split | Completed |
| OpenCV image loading | Completed |
| Image normalization | Completed |
| TensorFlow input pipeline | Completed |
| Baseline CNN architecture | Completed |
| Model compilation | Completed |
| CNN training | Completed |
| Official Test evaluation | Completed |
| Real-world image testing | Completed |
| Resize method comparison | Completed |
| RGB and HSV domain analysis | Completed |
| First Grad-CAM visualization | Completed |
| Grad-CAM comparison across real images | Pending |
| Controlled background-dependence experiments | Pending |
| Model improvement and retraining | Pending |

## 15. Current Findings and Limitations

The project has produced two important results.

**First: excellent performance on the controlled dataset.**

The baseline CNN achieved 99.9676% accuracy on the official Test partition, with only three classification errors.

**Second: poor generalization to real-world images.**

All five real apple photographs were incorrectly classified as Banana, despite very high Softmax scores.

These findings highlight an important distinction between benchmark performance and real-world model robustness.

Current limitations include:

- The dataset contains controlled images with relatively uniform backgrounds.
- Training and Validation were split by class, not by variety.
- The real-world evaluation currently uses only five apple photographs.
- The segmentation experiments do not have manually annotated ground-truth masks.
- The first Grad-CAM visualization is not sufficient to establish causal background dependence.
- The baseline CNN has not yet been tested with data augmentation or alternative architectures.

The next phase will focus on understanding the model's behavior before attempting to improve its performance.

## 16. Next Development Steps

The next development phase will follow a controlled experimental approach.

1. Generate Grad-CAM visualizations for the remaining real apple photographs.
2. Compare activation patterns and identify recurring regions of interest.
3. Perform controlled experiments to evaluate the contribution of fruit and background information.
4. Investigate the domain shift between Fruits-360 and real-world photographs.
5. Evaluate data augmentation strategies.
6. Investigate class weighting to address class imbalance.
7. Compare alternative CNN architectures.
8. Re-evaluate generalization using additional real-world images.
9. Document and compare experimental results.

The priority is to understand why the current model fails on real photographs before introducing architectural or preprocessing changes.

---

## 17. Git and Version Control

The project is versioned using Git and hosted on GitHub.

Repository:

[Classification_fruits_CNN](https://github.com/nguelenguebine06/Classification_fruits_CNN)

The repository includes:

- Python source scripts.
- README documentation.
- Requirements.
- Experimental metrics and CSV files.
- Relevant visualizations and Grad-CAM outputs.

The following resources are excluded through `.gitignore`:

- Original Fruits-360 dataset.
- Generated dataset files and manifests.
- Python virtual environments.
- Trained model checkpoints.
- Real-world test photographs.
- Temporary Python files.

This keeps the repository focused on source code, documentation and reproducible experimental evidence.

---

**Project objective:** Develop a reproducible CNN-based fruit classification system while investigating the gap between controlled benchmark performance and real-world generalization.
