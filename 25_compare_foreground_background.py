
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from importlib.util import spec_from_file_location, module_from_spec


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

MANIFEST_FILE = PROJECT_DIR / "data" / "dataset_manifest_split.csv"
IMAGE_TEST_DIR = PROJECT_DIR / "image_test"

OUTPUT_DIR = PROJECT_DIR / "graphiques"
MASK_DIR = OUTPUT_DIR / "segmentation_masks"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MASK_DIR.mkdir(parents=True, exist_ok=True)

STATS_FILE = (
    PROJECT_DIR / "models" /
    "foreground_background_statistics.csv"
)

SAMPLE_SIZE = 100
RANDOM_STATE = 42

IMAGE_HEIGHT = 100
IMAGE_WIDTH = 100

CLASS_NAME = "Apple"
SPLIT_NAME = "train"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

CHANNEL_NAMES = ["Red", "Green", "Blue"]


# ============================================================
# 2. REUSE EXISTING PREPROCESSING FUNCTION
# ============================================================

PIPELINE_PATH = PROJECT_DIR / "16_build_tf_data_pipeline.py"

spec = spec_from_file_location(
    "data_pipeline",
    PIPELINE_PATH
)

data_pipeline = module_from_spec(spec)
spec.loader.exec_module(data_pipeline)

load_and_preprocess_image = data_pipeline.load_and_preprocess_image


# ============================================================
# 3. LOAD DATA
# ============================================================

df = pd.read_csv(MANIFEST_FILE)

apple_train = df[
    (df["class_name"] == CLASS_NAME)
    & (df["split"] == SPLIT_NAME)
].copy()

apple_sample = apple_train.sample(
    n=SAMPLE_SIZE,
    random_state=RANDOM_STATE
)

real_image_paths = sorted(
    path for path in IMAGE_TEST_DIR.iterdir()
    if path.is_file()
    and path.suffix.lower() in SUPPORTED_EXTENSIONS
)

if not real_image_paths:
    raise ValueError("No real images found.")

print("Fruits-360 sample:", len(apple_sample))
print("Real photographs:", len(real_image_paths))


# ============================================================
# 4. PREPARE IMAGE GROUPS
# ============================================================

groups = {
    "Fruits-360": [],
    "Real photos": []
}

for image_path in apple_sample["image_path"]:

    image = load_and_preprocess_image(
        str(image_path).encode("utf-8")
    )

    groups["Fruits-360"].append(
        np.clip(image * 255, 0, 255).astype(np.uint8)
    )


for image_path in real_image_paths:

    image = load_and_preprocess_image(
        str(image_path).encode("utf-8")
    )

    groups["Real photos"].append(
        np.clip(image * 255, 0, 255).astype(np.uint8)
    )


# ============================================================
# 5. SEGMENTATION AND FOREGROUND/BACKGROUND ANALYSIS
# ============================================================

statistics = []
visual_samples = []

for group_name, images in groups.items():

    print(f"\n========== {group_name.upper()} ==========")

    for image_index, image_rgb in enumerate(images):

        # RGB -> HSV
        hsv = cv2.cvtColor(
            image_rgb,
            cv2.COLOR_RGB2HSV
        )

        # White background threshold
        lower_white = np.array([0, 0, 220])
        upper_white = np.array([180, 45, 255])

        white_mask = cv2.inRange(
            hsv,
            lower_white,
            upper_white
        )

        # Connected components
        num_labels, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                white_mask,
                connectivity=8
            )
        )

        # Identify white components connected to image edges
        edge_labels = np.unique(
            np.concatenate([
                labels[0, :],
                labels[-1, :],
                labels[:, 0],
                labels[:, -1]
            ])
        )

        # Exclude label 0 (non-white pixels)
        edge_labels = edge_labels[edge_labels != 0]

        # Background mask: only white components connected to edges
        background_mask = np.isin(
            labels,
            edge_labels
        ).astype(np.uint8)

        # Foreground mask
        foreground_mask = 1 - background_mask

        # Morphological closing
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (3, 3)
        )

        foreground_mask = cv2.morphologyEx(
            foreground_mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        # Keep the largest foreground component
        num_fg, fg_labels, fg_stats, fg_centroids = (
            cv2.connectedComponentsWithStats(
                foreground_mask.astype(np.uint8),
                connectivity=8
            )
        )

        if num_fg > 1:

            largest_label = 1 + np.argmax(
                fg_stats[1:, cv2.CC_STAT_AREA]
            )

            foreground_mask = (
                fg_labels == largest_label
            ).astype(np.uint8)

        background_mask = 1 - foreground_mask

        # RGB pixel values
        foreground_pixels = image_rgb[
            foreground_mask == 1
        ]

        background_pixels = image_rgb[
            background_mask == 1
        ]

        foreground_ratio = float(
            np.mean(foreground_mask)
        )

        background_ratio = float(
            np.mean(background_mask)
        )

        image_id = f"{group_name}_{image_index + 1:03d}"

        # Save mask for visual inspection
        mask_path = MASK_DIR / f"{image_id}_mask.png"

        cv2.imwrite(
            str(mask_path),
            foreground_mask * 255
        )

        # Keep selected samples for visual inspection
        if (
            group_name == "Real photos"
            or image_index < 5
        ):

            visual_samples.append({
                "name": image_id,
                "image": image_rgb,
                "mask": foreground_mask,
                "foreground_ratio": foreground_ratio
            })

        # Foreground and background statistics
        for region_name, pixels in [
            ("Foreground", foreground_pixels),
            ("Background", background_pixels)
        ]:

            if len(pixels) == 0:
                continue

            for channel_index, channel_name in enumerate(
                CHANNEL_NAMES
            ):

                channel_values = (
                    pixels[:, channel_index].astype(np.float32)
                    / 255.0
                )

                statistics.append({
                    "group": group_name,
                    "region": region_name,
                    "channel": channel_name,
                    "mean": float(np.mean(channel_values)),
                    "std": float(np.std(channel_values)),
                    "pixel_count": len(pixels)
                })

        statistics.append({
            "group": group_name,
            "region": "Segmentation",
            "channel": "Area ratio",
            "mean": foreground_ratio,
            "std": np.nan,
            "pixel_count": len(foreground_pixels)
        })

    print("Images processed:", len(images))


# ============================================================
# 6. SAVE STATISTICS
# ============================================================

stats_df = pd.DataFrame(statistics)

stats_df.to_csv(
    STATS_FILE,
    index=False
)

print("\n========== STATISTICS ==========")
print(
    stats_df.to_string(index=False)
)


# ============================================================
# 7. VISUALIZE SEGMENTATION SAMPLES
# ============================================================

fig, axes = plt.subplots(
    len(visual_samples),
    2,
    figsize=(8, 3 * len(visual_samples))
)

if len(visual_samples) == 1:
    axes = np.expand_dims(axes, axis=0)

for row_index, sample in enumerate(visual_samples):

    axes[row_index, 0].imshow(sample["image"])
    axes[row_index, 0].set_title(
        f'{sample["name"]} - Original'
    )
    axes[row_index, 0].axis("off")

    axes[row_index, 1].imshow(
        sample["mask"],
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[row_index, 1].set_title(
        f'Foreground mask - {sample["foreground_ratio"]:.2%}'
    )

    axes[row_index, 1].axis("off")


plt.tight_layout()

visual_path = (
    OUTPUT_DIR / "foreground_background_masks.png"
)

plt.savefig(
    visual_path,
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 8. FINAL SUMMARY
# ============================================================

print("\n========== ANALYSIS COMPLETED ==========")
print("Statistics:", STATS_FILE)
print("Mask visualization:", visual_path)
print("Individual masks:", MASK_DIR)
