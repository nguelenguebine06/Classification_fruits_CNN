
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

IMAGE_TEST_DIR = PROJECT_DIR / "image_test"

OUTPUT_DIR = PROJECT_DIR / "graphiques"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STATS_FILE = (
    PROJECT_DIR / "models" /
    "border_central_hsv_statistics.csv"
)

SAMPLE_VISUAL_FILE = (
    OUTPUT_DIR / "border_central_regions.png"
)

HISTOGRAM_FILE = (
    OUTPUT_DIR / "border_central_hsv_histograms.png"
)

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

BORDER_RATIO = 0.10
CENTRAL_RATIO = 0.80

CHANNEL_NAMES = [
    "Hue",
    "Saturation",
    "Value"
]


# ============================================================
# 2. LOAD REAL IMAGES
# ============================================================

image_paths = sorted(
    path for path in IMAGE_TEST_DIR.iterdir()
    if path.is_file()
    and path.suffix.lower() in SUPPORTED_EXTENSIONS
)

if not image_paths:
    raise ValueError("No real images found.")

print("Number of images:", len(image_paths))


# ============================================================
# 3. DEFINE SPATIAL REGIONS
# ============================================================

statistics = []

region_distributions = {
    "Border": {
        "Hue": [],
        "Saturation": [],
        "Value": []
    },
    "Center": {
        "Hue": [],
        "Saturation": [],
        "Value": []
    }
}

visual_samples = []

for image_path in image_paths:

    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise ValueError(
            f"Unable to load image: {image_path}"
        )

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    image_hsv = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2HSV
    )

    height, width = image_hsv.shape[:2]

    # Border: four peripheral bands
    border_mask = np.zeros(
        (height, width),
        dtype=bool
    )

    border_y = int(height * BORDER_RATIO)
    border_x = int(width * BORDER_RATIO)

    border_mask[:border_y, :] = True
    border_mask[height - border_y:, :] = True
    border_mask[:, :border_x] = True
    border_mask[:, width - border_x:] = True

    # Center: central 80% of image
    center_mask = np.zeros(
        (height, width),
        dtype=bool
    )

    center_y = int(height * (1 - CENTRAL_RATIO) / 2)
    center_x = int(width * (1 - CENTRAL_RATIO) / 2)

    center_mask[
        center_y:height - center_y,
        center_x:width - center_x
    ] = True

    regions = {
        "Border": border_mask,
        "Center": center_mask
    }

    print(f"\n========== {image_path.name} ==========")

    for region_name, region_mask in regions.items():

        region_pixels = image_hsv[region_mask]

        print(
            f"\n{region_name} pixels:",
            len(region_pixels)
        )

        for channel_index, channel_name in enumerate(
            CHANNEL_NAMES
        ):

            values = region_pixels[
                :, channel_index
            ].astype(np.float32)

            region_distributions[
                region_name
            ][channel_name].append(values)

            statistics.append({
                "image": image_path.name,
                "region": region_name,
                "channel": channel_name,
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "p10": float(np.percentile(values, 10)),
                "p25": float(np.percentile(values, 25)),
                "median": float(np.median(values)),
                "p75": float(np.percentile(values, 75)),
                "p90": float(np.percentile(values, 90))
            })

            print(
                f"{channel_name}: "
                f"mean={np.mean(values):.2f}, "
                f"median={np.median(values):.2f}, "
                f"std={np.std(values):.2f}"
            )

    visual_samples.append({
        "name": image_path.name,
        "image": image_rgb,
        "border": border_mask,
        "center": center_mask
    })


# ============================================================
# 4. SAVE STATISTICS
# ============================================================

stats_df = pd.DataFrame(statistics)

stats_df.to_csv(
    STATS_FILE,
    index=False
)

print("\n========== HSV STATISTICS ==========")
print(stats_df.to_string(index=False))


# ============================================================
# 5. VISUALIZE SPATIAL REGIONS
# ============================================================

fig, axes = plt.subplots(
    len(visual_samples),
    3,
    figsize=(12, 4 * len(visual_samples))
)

if len(visual_samples) == 1:
    axes = np.expand_dims(axes, axis=0)

for index, sample in enumerate(visual_samples):

    axes[index, 0].imshow(sample["image"])
    axes[index, 0].set_title(
        f'{sample["name"]} - Original'
    )

    axes[index, 1].imshow(
        sample["border"],
        cmap="gray"
    )
    axes[index, 1].set_title("Border region")

    axes[index, 2].imshow(
        sample["center"],
        cmap="gray"
    )
    axes[index, 2].set_title("Center region")

    for axis in axes[index]:
        axis.axis("off")

plt.tight_layout()

plt.savefig(
    SAMPLE_VISUAL_FILE,
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 6. COMPARE HSV DISTRIBUTIONS
# ============================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(16, 5)
)

for channel_index, channel_name in enumerate(
    CHANNEL_NAMES
):

    for region_name in ["Border", "Center"]:

        values = np.concatenate(
            region_distributions[
                region_name
            ][channel_name]
        )

        axes[channel_index].hist(
            values,
            bins=50,
            density=True,
            histtype="step",
            linewidth=1.8,
            label=region_name
        )

    axes[channel_index].set_title(
        f"{channel_name} distribution"
    )

    axes[channel_index].set_xlabel(
        channel_name
    )

    axes[channel_index].set_ylabel(
        "Density"
    )

    axes[channel_index].legend()
    axes[channel_index].grid(alpha=0.2)

plt.suptitle(
    "HSV Distributions: Border vs Center",
    fontsize=14
)

plt.tight_layout()

plt.savefig(
    HISTOGRAM_FILE,
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 7. FINAL SUMMARY
# ============================================================

print("\n========== ANALYSIS COMPLETED ==========")
print("Statistics:", STATS_FILE)
print("Regions:", SAMPLE_VISUAL_FILE)
print("Histograms:", HISTOGRAM_FILE)
