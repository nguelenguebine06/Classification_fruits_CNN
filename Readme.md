# Fruit Classification with CNN – Fruits-360

> Development of a multi-class fruit image classification model using a Convolutional Neural Network (CNN) built from scratch with TensorFlow and Keras.

## 1. Project Overview

The objective of this project is to develop a deep learning model capable of classifying fruit images into three categories:

- Apple
- Banana
- Cherry

The project uses the Fruits-360 dataset with images maintained at a resolution of **100 × 100 pixels**.

Unlike Transfer Learning approaches, the CNN architecture will be designed and trained entirely from scratch.

## 2. Technical Environment

| Component | Configuration |
|---|---|
| Programming language | Python |
| Deep Learning framework | TensorFlow / Keras |
| Computer Vision approach | CNN from scratch |
| Image resolution | 100 × 100 pixels |
| Number of classes | 3 |
| Dataset | Fruits-360 |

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

- **Apple:** all apple varieties.
- **Banana:** all banana varieties.
- **Cherry:** all cherry varieties.

This grouping allows the model to learn the general characteristics of each fruit category rather than distinguishing individual varieties.

### Dataset distribution

| Class | Training | Test |
|---|---:|---:|
| Apple | 16,571 | 5,506 |
| Banana | 2,141 | 719 |
| Cherry | 9,182 | 3,048 |
| **Total** | **27,900** | **9,273** |

Total selected images: **37,173**.

## 4. Exploratory Data Analysis (EDA)

The initial dataset exploration focused on:

- Identifying the dataset structure.
- Detecting the available fruit categories.
- Grouping varieties into three main classes.
- Counting images in Training and Test.
- Analyzing class distribution.

### Class imbalance

The dataset presents a significant class imbalance:

- Apple: approximately 59.4% of training images.
- Banana: approximately 7.7%.
- Cherry: approximately 32.9%.

Banana is substantially underrepresented compared with Apple.

Several strategies to address this imbalance will be explored and evaluated during the training phase, including:

- Data augmentation for underrepresented classes.
- Class weighting (class_weight).
- Comparison of different approaches to assess their impact on model performance.

The final strategy will be selected based on experimental results.

### Distribution visualization

The class distribution is visualized using Matplotlib.

![graphiques/class_distribution.png](graphiques/class_distribution.png)

Generated output:

```text
graphiques/
└── class_distribution.png
```

## 5. Project Progress

| Stage | Status |
|---|---|
| Project definition | Completed |
| Dataset selection | Completed |
| Selection of three classes | Completed |
| Dataset exploration | Completed |
| Class distribution analysis | Completed |
| Class distribution visualization | Completed |
| TensorFlow environment setup | Pending |
| Image preprocessing | Pending |
| CNN architecture design | Pending |
| Model training | Pending |
| Model evaluation | Pending |
| Prediction and inference | Pending |

## 6. Planned CNN Development

The next development stages are:

1. Configure the TensorFlow environment.
2. Load and preprocess images.
3. Analyze image characteristics and visualize samples.
4. Design a CNN architecture from scratch.
5. Train the model.
6. Evaluate performance using appropriate classification metrics.
7. Analyze the confusion matrix and classification report.
8. Implement image prediction.

## 7. Project Structure

```text
Classification_fruits_CNN/
│
├── fruits-360_100x100/
│   └── fruits-360/
│       ├── Training/
│       └── Test/
│
├── graphiques/
│   └── class_distribution.png
│
├── 01_explore_dataset.py
├── 02_class_distribution.py
├── README.md
└── requirements.txt
```


### 4.3 Visual Data Inspection

A visual inspection was performed using OpenCV to examine representative samples from the three selected classes.

Three images per class were randomly selected from the Training dataset.

**Main observations:**

- **Apple:** Generally rounded shapes, with variations in color (red, brown and yellow) and surface texture.
- **Banana:** Elongated shapes with variations in orientation, appearance and color.
- **Cherry:** Predominantly rounded shapes, with different colors including red, dark red and yellow.

**Key findings:**

- Images have a relatively uniform white background.
- Fruits are generally isolated and clearly visible.
- Significant visual variations exist within the same semantic class.
- Cherry varieties demonstrate that color alone is insufficient for classification, as some cherries are yellow rather than red.
- The CNN will need to learn representative visual features rather than relying exclusively on color.

These observations support the use of a CNN capable of automatically learning spatial and visual features.

**Image technical properties:**

| Property | Observed value |
|---|---|
| Width | 100 pixels |
| Height | 100 pixels |
| Color channels | 3 (BGR with OpenCV) |
| Data type | `uint8` |
| Pixel value range | 0–255 |

The images are converted from BGR to RGB for correct visualization with Matplotlib.

**Generated output:**

```text
graphiques/
└── sample_images.png
```
### 4.4 Global Variety Visualization

A global visual inspection was performed using OpenCV and Matplotlib to examine the diversity of the selected fruit varieties.

Unlike the previous sample visualization, this analysis selects one random image from each subfolder in the Training dataset.

A total of **52 varieties** were inspected across the three semantic classes.

#### Number of varieties inspected

| Class | Number of varieties | Images visualized |
|---|---:|---:|
| Apple | 30 | 30 |
| Banana | 6 | 6 |
| Cherry | 16 | 16 |
| **Total** | **52** | **52** |

#### Visual analysis and observations

**Apple — 30 varieties**

- Significant variations in shape, size and surface appearance.
- Wide color diversity, including red, green, yellow and brown tones.
- Some varieties present irregular shapes and visible surface imperfections.
- Certain varieties exhibit similar visual characteristics despite belonging to different subfolders.

**Banana — 6 varieties**

- Differences in shape, orientation and curvature.
- Color variations between yellow, greenish and reddish appearances.
- Banana Red presents a significantly different appearance from the other banana varieties.
- Morphological characteristics appear particularly relevant for distinguishing this class.

**Cherry — 16 varieties**

- Predominantly rounded shapes.
- Significant color variations, ranging from bright red to dark red, purple and yellow.
- Cherry Wax varieties show particularly diverse colors.
- Some varieties have very similar shapes but different colors and surface characteristics.

#### Key findings

The global visualization highlights two important classification challenges:

1. **Intra-class variability:** images belonging to the same semantic class can have significantly different visual characteristics.
2. **Inter-class similarities:** different fruit categories may share certain visual properties, particularly shape and color.

The analysis also demonstrates that color alone is insufficient for reliable classification. The CNN will need to learn a combination of spatial, morphological, texture and color features.

#### Image technical properties

One image was randomly selected from each subfolder and inspected using OpenCV.

| Property | Observed value |
|---|---|
| Number of inspected images | 52 |
| Image width | 100 pixels |
| Image height | 100 pixels |
| Color channels | 3 |
| OpenCV color order | BGR |
| Data type | `uint8` |
| Pixel value range | 0–255 |
| Expected tensor shape | `(100, 100, 3)` |

All 52 inspected images were successfully loaded and presented the expected resolution, three color channels and data type.

The images are converted from BGR to RGB for correct visualization with Matplotlib.

#### Methodology

- Dataset split: `Training`.
- Image selection: one random image per subfolder.
- Random seed: `42`.
- Image loading: OpenCV (`cv2.imread`).
- Color conversion: BGR to RGB.
- Visualization: Matplotlib.
- Resolution: 100 × 100 pixels.

#### Generated outputs

Three visualization plots were generated and saved in the `graphiques/` directory:

- Apple : 

![graphiques/varieties_apple.png](graphiques/varieties_apple.png)

- Banana : 

![graphiques/varieties_banana.png](graphiques/varieties_banana.png)

- Cherry : 

![graphiques/varieties_cherry.png](graphiques/varieties_cherry.png)

```text
graphiques/
├── varieties_apple.png
├── varieties_banana.png
└── varieties_cherry.png
```
### 4.5 RGB Histogram Analysis: Original vs. Segmented Images

A comparative RGB histogram analysis was performed to investigate the influence of the white background on the color distributions of the selected fruit varieties.

The analysis compares two representations:

- **Original images:** fruit and white background.
- **Segmented images:** fruit pixels selected using a binary segmentation mask.

All available images from each variety in the Training dataset were included.

#### Methodology

The following processing pipeline was applied:

1. Load each image using OpenCV.
2. Convert the image from BGR to HSV.
3. Identify pixels potentially belonging to the white background using HSV thresholding.
4. Detect background components connected to the image borders.
5. Generate a binary foreground mask.
6. Apply the mask to the original image.
7. Calculate RGB histograms for both original and segmented images.
8. Aggregate the histograms across all images belonging to each variety.
9. Normalize each channel histogram independently.

**Segmentation parameters:**

| Parameter | Value |
|---|---|
| Color space | HSV |
| Lower threshold | `[0, 0, 220]` |
| Upper threshold | `[180, 45, 255]` |
| Connectivity | 8 |
| Morphological operation | Closing |
| Kernel size | 3 × 3 |
| Foreground | 255 |
| Background | 0 |

#### Histogram Comparison

For each variety, six curves were generated:

- Red channel: original and segmented.
- Green channel: original and segmented.
- Blue channel: original and segmented.

Solid lines represent original images, while dashed lines represent segmented images.

The histograms are normalized independently to allow comparison of their distribution shapes.

#### Main Observations

**Apple**

- RGB distributions change noticeably after background segmentation.
- Color intensity distributions become more pronounced once background pixels are excluded.
- Several varieties exhibit distinct distributions across the three RGB channels.
- Some high-intensity values remain, but there is no systematic dominant peak at intensity 255 across the varieties.

**Banana**

- The segmented histograms reveal clearer color distributions for individual varieties.
- Red and green channels are generally concentrated in intermediate and high intensity ranges, while blue often exhibits stronger concentrations at lower intensities.
- Banana Lady Finger 1 presents a particularly distinctive profile, with a pronounced red peak around intensity 200 and a strong blue concentration near zero.
- Banana Red 1 exhibits a different chromatic distribution from the yellow banana varieties.
- The previously observed dominant peaks associated with the white background are substantially reduced after segmentation.

**Cherry**

- Several varieties exhibit strong concentrations at low pixel intensities.
- Differences between red, green and blue channel distributions become more apparent.
- Dark, red and yellow cherry varieties exhibit different chromatic profiles.
- Some varieties show pronounced peaks in individual channels, while others have broader distributions.
- High-intensity values may still occur, but they are no longer systematically dominated by the white background.

#### Key Findings

The comparison demonstrates that background pixels have a significant influence on RGB histogram distributions.

After segmentation, the histograms represent the relative distribution of pixel intensities within the detected fruit regions rather than the entire image.

As a result:

- The relative contribution of fruit colors increases.
- Color distributions become more visible.
- Differences between individual varieties can be observed more clearly.
- The influence of the white background on the histograms is substantially reduced.

It is important to note that these changes do not mean that the fruit colors themselves have changed. They result from excluding background pixels and recalculating the relative frequencies over the remaining foreground pixels.

The analysis also highlights that RGB histograms describe color distributions but do not preserve spatial information about pixel locations.

#### Generated Outputs

Three comparative visualization plots were generated and saved in the `graphiques/` directory:

```text
graphiques/
├── histograms_comparison_apple.png
├── histograms_comparison_banana.png
└── histograms_comparison_cherry.png
```

#### Limitations and Next Steps

The HSV-based segmentation is an approximation. It may remove some bright fruit pixels or retain some background pixels incorrectly classified as foreground.

Furthermore, histogram distributions alone cannot describe the spatial arrangement of colors or the shape of the fruit.

A quantitative segmentation quality analysis is therefore planned to investigate:

- Foreground pixel ratio.
- White pixel ratio before segmentation.
- White pixel ratio remaining after segmentation.
- Potential loss of fruit pixels during segmentation.

These measurements will help assess the reliability of the segmentation masks before finalizing the preprocessing strategy for CNN training.

### 4.6 RGB Histogram Analysis: Background-Removed Images

Following the comparative analysis, a separate RGB histogram analysis was performed using only the segmented fruit regions.

The objective is to examine the chromatic distributions of each fruit variety without the direct contribution of the white background.

All available images from each variety in the Training dataset were processed.

#### Methodology

The following processing pipeline was applied:

1. Load each image using OpenCV.
2. Convert the image from BGR to HSV.
3. Identify potential white background pixels using HSV thresholding.
4. Detect background components connected to the image borders.
5. Generate a binary foreground mask.
6. Calculate RGB histograms using only the pixels selected by the foreground mask.
7. Aggregate the histograms across all images belonging to each variety.
8. Normalize each channel histogram independently.

The histogram calculation uses the segmentation mask as the pixel selection criterion. Consequently, pixels classified as background are excluded from the calculation.

**Histogram normalization:**

For each RGB channel, the histogram is normalized by the total number of selected foreground pixels:

\[
H_c(k)=\frac{n_c(k)}{\sum_{j=0}^{255}n_c(j)}
\]

Where:

- \(H_c(k)\) represents the relative frequency of intensity \(k\).
- \(n_c(k)\) represents the number of foreground pixels with intensity \(k\).
- \(c\) represents the Red, Green or Blue channel.

This normalization allows the comparison of distribution shapes independently of the number of foreground pixels.

#### Generated Visualizations

Three independent RGB histogram plots were generated, one for each fruit family.

Each subplot represents one variety and contains three curves:

- Red channel.
- Green channel.
- Blue channel.

The horizontal axis represents pixel intensity (0–255), while the vertical axis represents relative frequency.

The visualizations include all available Training images belonging to each variety.

#### Main Observations

**Apple**

- The varieties exhibit diverse RGB intensity distributions.
- Several varieties show distinct concentrations across the red, green and blue channels.
- Some varieties have broad distributions, while others exhibit more pronounced intensity peaks.
- Green and red channel distributions are often prominent in varieties with mixed red and green coloration.
- The results highlight substantial chromatic variability within the Apple family.

**Banana**

- Yellow banana varieties generally show different distributions between the red, green and blue channels.
- Banana 1 and Banana 2 exhibit strong blue-channel concentrations at low intensities.
- Banana 3 and Banana 4 present broader distributions across the RGB channels.
- Banana Lady Finger 1 displays a pronounced red-channel peak around intensity 200 and a strong blue-channel concentration near zero.
- Banana Red 1 presents a distinct distribution compared with the yellow banana varieties.

**Cherry**

- Several varieties exhibit strong concentrations at low pixel intensities.
- Red and dark cherry varieties display different RGB distribution profiles.
- Cherry Rainier varieties show important contributions from the red channel at higher intensities.
- Yellow cherry varieties exhibit different distributions from the darker varieties.
- Some varieties present pronounced peaks in individual channels, while others show broader intensity distributions.

#### Key Findings

The background-removed histograms provide a more focused representation of the color distributions within the detected fruit regions.

The exclusion of background pixels changes the relative frequency of the observed intensities. Consequently, fruit color variations become more visible than in the original image histograms.

The analysis confirms that:

- RGB distributions vary considerably between fruit varieties.
- Some varieties exhibit distinctive chromatic profiles.
- Other varieties have similar distributions, indicating that color histograms alone may not be sufficient for reliable variety discrimination.
- Histogram analysis does not preserve spatial information, such as fruit shape, texture or the spatial arrangement of colors.

These findings support the use of CNNs, which can learn both color and spatial features directly from images.

#### Generated Outputs

The following visualization files were generated and saved in the `graphiques/` directory:

```text
graphiques/
├── histograms_no_background_apple.png
├── histograms_no_background_banana.png
└── histograms_no_background_cherry.png
```

#### Limitations and Next Steps

The histogram analysis depends directly on the quality of the segmentation masks.

Incorrectly retained background pixels or fruit pixels removed during segmentation can influence the resulting distributions.

Furthermore, RGB histograms provide global color statistics and do not describe the spatial structure of the fruit.

The next step is to evaluate segmentation quality quantitatively before deciding whether background removal should be incorporated into the final CNN preprocessing pipeline.

## 4.7 EDA Conclusion

The Exploratory Data Analysis (EDA) provided a better understanding of the Fruits-360 dataset and its visual characteristics before building the CNN classification model.

The analysis covered the following aspects:

- **Class distribution:** Analysis of the three selected classes: Apple, Banana and Cherry.
- **Variety inspection:** Visual inspection of the 52 varieties included in the selected dataset.
- **Image properties:** Verification of image dimensions, number of channels and data types. All inspected images were confirmed to be 100 × 100 pixels, with three color channels and `uint8` values.
- **RGB histogram analysis:** Examination of color distributions across the original images and comparison with segmented images.
- **Background analysis:** Identification of the influence of the white background on RGB histograms.
- **Image segmentation:** Implementation of an OpenCV-based approach to separate fruit regions from the white background.
- **Quantitative evaluation:** Analysis of foreground pixel ratios and white pixel ratios before and after segmentation.
- **Visual inspection:** Detailed inspection of selected Apple varieties, particularly Apple 23 and Apple 7, to identify segmentation limitations.

### Main Findings

The EDA highlighted several important observations:

1. The white background has a significant influence on the original RGB histograms. Removing background pixels makes the color distributions of fruit regions more visible.
2. The three fruit classes exhibit different color distributions, with additional variations between individual varieties.
3. The segmentation algorithm generally preserves the main fruit regions and provides a useful way to study foreground color characteristics.
4. Some limitations remain, including residual background pixels, imperfect boundaries and partial removal of thin structures such as stems.
5. Foreground Pixel Ratio describes the proportion of pixels retained by the segmentation process. It should not be interpreted as a segmentation accuracy metric.

### Segmentation Decision

The current OpenCV segmentation method is retained for the next stages of the project.

Its main parameters are:

| Parameter | Selected value |
|---|---|
| Color space | HSV |
| Lower threshold | `[0, 0, 220]` |
| Upper threshold | `[180, 45, 255]` |
| Connectivity | 8 |
| Morphological operation | Closing |
| Kernel | Elliptical 3 × 3 |
| Component selection | Largest connected foreground component |

The segmentation is considered an experimental preprocessing approach rather than a ground-truth object mask. Since no manually annotated reference masks are available, segmentation accuracy cannot be established using IoU or Dice scores.

### EDA Limitations

The analysis has several limitations:

- The segmentation relies on the assumption that the white background is connected to the image borders.
- Thin fruit structures, especially stems, may be partially removed.
- Global RGB histograms do not preserve spatial information.
- Foreground pixel ratios do not directly measure segmentation quality.
- No manually annotated masks are available for objective segmentation validation.

Overall, the EDA established a visual and statistical baseline for the dataset and identified both the benefits and limitations of background removal.

---

## 5. Data Preparation

This phase focuses on preparing a structured and reliable dataset for CNN training. It follows the exploratory data analysis (EDA) and establishes the data organization required for the subsequent preprocessing and model development stages.

### 5.1. Dataset Manifest Generation

A dataset manifest was created to centralize the metadata associated with each image.

The manifest was generated using `11_create_dataset_manifest.py` and exported to:

`data/dataset_manifest.csv`

Each record contains the following information:

| Column | Description |
|---|---|
| `image_path` | Absolute path to the image |
| `class_name` | Main classification label: Apple, Banana or Cherry |
| `variety_name` | Original fruit variety |
| `split` | Original dataset partition: train or test |

The original 52 varieties were preserved as metadata, while the classification task was restricted to three main classes.

**Dataset summary:**

| Class | Varieties | Training Images | Test Images |
|---|---:|---:|---:|
| Apple | 30 | 16,571 | 5,506 |
| Banana | 6 | 2,141 | 719 |
| Cherry | 16 | 9,182 | 3,048 |
| **Total** | **52** | **27,894** | **9,273** |

The resulting manifest contains 37,167 image records.

### 5.2. Dataset Manifest Validation

The manifest was validated using `12_validate_dataset_manifest.py`.

The validation process included:

- Verification of required columns.
- Detection of missing values.
- Verification that all referenced image paths exist.
- Detection of duplicate image paths.
- Verification of the three expected classes.
- Verification of the original Training and Test partitions.
- Verification of the number of varieties per class.

**Validation result:** All checks passed successfully. No missing values, invalid image paths or duplicate paths were detected.

### 5.3. Training, Validation and Test Split

The original Training partition was divided into two subsets to create independent training and validation datasets.

The split was performed using Scikit-learn's `train_test_split` function, with stratification based on the main fruit class.

Configuration:

- Training proportion: 80%
- Validation proportion: 20%
- Random state: 42
- Stratification variable: `class_name`

The original Test partition was preserved without modification to ensure an independent final evaluation.

The resulting manifest was exported to:

`data/dataset_manifest_split.csv`

**Final dataset distribution:**

| Dataset | Number of Images | Proportion |
|---|---:|---:|
| Training | 22,315 | 60.05% |
| Validation | 5,579 | 15.01% |
| Test | 9,273 | 24.94% |
| **Total** | **37,167** | **100%** |

**Class distribution after splitting:**

| Class | Training | Validation | Test |
|---|---:|---:|---:|
| Apple | 13,257 | 3,314 | 5,506 |
| Banana | 1,713 | 428 | 719 |
| Cherry | 7,345 | 1,837 | 3,048 |

The class proportions remain approximately consistent across all three subsets.

This stratified approach preserves the original class distribution while ensuring that the validation and test datasets remain separate from the training data.

### 5.4. Methodological Considerations

Several decisions were made during dataset preparation:

- **Three-class classification:** Apple, Banana and Cherry are the target classes.
- **Variety preservation:** Original variety information is retained for subsequent performance analysis.
- **Stratified splitting:** The split is performed at the class level, not at the variety level. Consequently, varieties may appear in both Training and Validation.
- **Independent test set:** The official Test partition is kept untouched and reserved for final model evaluation.
- **Reproducibility:** A fixed random seed (`random_state=42`) ensures that the split can be reproduced.

The validation set will be used for model selection and hyperparameter tuning. The test set will only be used for final evaluation.

### 5.5. Data Preparation Status

The following components have been completed:

| Component | Status |
|---|---|
| Dataset manifest generation | Completed |
| Manifest integrity validation | Completed |
| Training / Validation split | Completed |
| Test partition preservation | Completed |
| Image loading and preprocessing | Pending |
| Pixel normalization | Pending |
| TensorFlow input pipeline | Pending |

The next stage will focus on image preprocessing, including image loading with OpenCV, color space conversion, data type conversion and pixel normalization before feeding the images into the CNN.
*The project structure will evolve as development progresses.*