
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import random


# 1. PROJECT PATHS
PROJECT_DIR = Path(__file__).resolve().parent

DATASET_DIR = (
    PROJECT_DIR
    / "fruits-360_100x100"
    / "fruits-360"
    / "Training"
    / "Apple 7"
)

OUTPUT_DIR = PROJECT_DIR / "graphiques"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "inspection_segmentation_apple7.png"


# 2. SEGMENTATION PARAMETERS
LOWER_WHITE = np.array([0, 0, 220])
UPPER_WHITE = np.array([180, 45, 255])

# 3. SEGMENTATION FUNCTION
def segment_fruit(image):

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    white_mask = cv2.inRange(
        hsv,
        LOWER_WHITE,
        UPPER_WHITE
    )

    # Identify connected white components
    # connected to image borders

    num_labels, labels = cv2.connectedComponents(
        white_mask,
        connectivity=8
    )

    background = np.zeros_like(white_mask)

    border_labels = np.unique(
        np.concatenate([
            labels[0, :],
            labels[-1, :],
            labels[:, 0],
            labels[:, -1]
        ])
    )

    for label in border_labels:
        if label != 0:
            background[labels == label] = 255

    # Initial foreground mask
    mask = cv2.bitwise_not(background)

    # Morphological closing
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Keep the largest foreground component
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    if num_labels > 1:

        largest_label = 1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )

        mask = np.zeros_like(mask)
        mask[labels == largest_label] = 255

    extracted = cv2.bitwise_and(
        image,
        image,
        mask=mask
    )

    foreground_ratio = (
        np.count_nonzero(mask)
        / mask.size
    ) * 100

    return mask, extracted, foreground_ratio


# 4. SELECT RANDOM IMAGES
if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset directory not found: {DATASET_DIR}"
    )

image_files = list(DATASET_DIR.glob("*.jpg"))

if len(image_files) < 9:
    raise ValueError(
        f"Expected at least 9 images, found {len(image_files)}"
    )

random.seed(42)

selected_images = random.sample(
    image_files,
    9
)


# 5. VISUAL INSPECTION
fig, axes = plt.subplots(
    9,
    3,
    figsize=(12, 27)
)

fig.suptitle(
    "Segmentation Inspection - Apple 7",
    fontsize=16,
    fontweight="bold"
)

for row, image_path in enumerate(selected_images):

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    mask, extracted, ratio = segment_fruit(image)

    original_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    extracted_rgb = cv2.cvtColor(
        extracted,
        cv2.COLOR_BGR2RGB
    )

    # Original image
    axes[row, 0].imshow(original_rgb)
    axes[row, 0].set_title(
        f"Original\n{image_path.name}",
        fontsize=8
    )

    # Binary mask
    axes[row, 1].imshow(
        mask,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[row, 1].set_title(
        f"Mask\nForeground: {ratio:.2f}%",
        fontsize=8
    )

    # Extracted fruit
    axes[row, 2].imshow(extracted_rgb)
    axes[row, 2].set_title(
        "Extracted fruit",
        fontsize=8
    )

    for col in range(3):
        axes[row, col].axis("off")


plt.tight_layout(rect=[0, 0, 1, 0.98])

plt.savefig(
    OUTPUT_FILE,
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print(f"Inspection saved to: {OUTPUT_FILE}")
