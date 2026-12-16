
from pathlib import Path
import csv

import cv2
import numpy as np


# 1. CONFIGURATION
PROJECT_DIR = Path(__file__).resolve().parent

DATASET_DIR = (
    PROJECT_DIR
    / "fruits-360_100x100"
    / "fruits-360"
    / "Training"
)

OUTPUT_DIR = PROJECT_DIR / "graphiques"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["Apple", "Banana", "Cherry"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# 2. SEGMENTATION
def segment_white_background(image):

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_white = np.array([0, 0, 220])
    upper_white = np.array([180, 45, 255])

    white_candidates = cv2.inRange(
        hsv,
        lower_white,
        upper_white
    )

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            white_candidates,
            connectivity=8
        )
    )

    border_labels = np.concatenate([
        labels[0, :],
        labels[-1, :],
        labels[:, 0],
        labels[:, -1]
    ])

    background_labels = np.unique(border_labels)
    background_labels = background_labels[
        background_labels != 0
    ]

    mask = np.ones(
        image.shape[:2],
        dtype=np.uint8
    ) * 255

    for label in background_labels:
        mask[labels == label] = 0

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    if num_labels > 1:

        largest_label = 1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )

        mask = np.where(
            labels == largest_label,
            255,
            0
        ).astype(np.uint8)

    return mask, white_candidates


# 3. CALCUL DES INDICATEURS
def evaluate_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Image illisible : {image_path}")
        return None

    mask, white_candidates = segment_white_background(image)

    total_pixels = mask.size

    foreground_pixels = np.count_nonzero(mask)

    white_pixels_before = np.count_nonzero(
        white_candidates
    )

    white_pixels_after = np.count_nonzero(
        (white_candidates > 0) & (mask > 0)
    )

    foreground_ratio = (
        foreground_pixels / total_pixels
    ) * 100

    white_ratio_before = (
        white_pixels_before / total_pixels
    ) * 100

    white_ratio_after = (
        white_pixels_after / foreground_pixels
    ) * 100 if foreground_pixels > 0 else 0

    return {
        "foreground_ratio": foreground_ratio,
        "white_ratio_before": white_ratio_before,
        "white_ratio_after": white_ratio_after
    }


# 4. PARCOURS DU DATASET
results = []

for class_name in CLASSES:

    class_folders = sorted([
        folder
        for folder in DATASET_DIR.iterdir()
        if folder.is_dir()
        and folder.name.lower().startswith(
            class_name.lower()
        )
    ])

    for folder in class_folders:

        image_paths = sorted([
            path
            for path in folder.iterdir()
            if path.suffix.lower() in IMAGE_EXTENSIONS
        ])

        metrics = []

        for image_path in image_paths:

            values = evaluate_image(image_path)

            if values is not None:
                metrics.append(values)

        if not metrics:
            continue

        foreground = np.array([
            item["foreground_ratio"]
            for item in metrics
        ])

        white_before = np.array([
            item["white_ratio_before"]
            for item in metrics
        ])

        white_after = np.array([
            item["white_ratio_after"]
            for item in metrics
        ])

        results.append({
            "class": class_name,
            "variety": folder.name,
            "image_count": len(metrics),

            "foreground_ratio_mean": np.mean(foreground),
            "foreground_ratio_median": np.median(foreground),

            "white_ratio_before_mean": np.mean(white_before),
            "white_ratio_after_mean": np.mean(white_after),

        })

        print(
            f"{folder.name:<30} "
            f"Images: {len(metrics):>4} | "
            f"Foreground: {np.mean(foreground):6.2f}% | "
            f"White before: {np.mean(white_before):6.2f}% | "
            f"White after: {np.mean(white_after):6.2f}%"
        )

# 5. EXPORT CSV
output_file = (
    OUTPUT_DIR
    / "segmentation_quality_by_variety.csv"
)

fieldnames = [
    "class",
    "variety",
    "image_count",
    "foreground_ratio_mean",
    "foreground_ratio_median",
    "white_ratio_before_mean",
    "white_ratio_after_mean"
]

with open(
    output_file,
    mode="w",
    newline="",
    encoding="utf-8-sig"
) as csv_file:

    writer = csv.DictWriter(
        csv_file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)


print("\n====================================")
print("SEGMENTATION EVALUATION COMPLETED")
print("====================================")
print(f"Results saved: {output_file}")
