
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
    "real_images_hsv_statistics.csv"
)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

LOWER_WHITE = np.array([0, 0, 220])
UPPER_WHITE = np.array([180, 45, 255])

CHANNEL_NAMES = ["Hue", "Saturation", "Value"]


# ============================================================
# 2. LOAD REAL IMAGES
# ============================================================

image_paths = sorted(
    path for path in IMAGE_TEST_DIR.iterdir()
    if path.is_file()
    and path.suffix.lower() in SUPPORTED_EXTENSIONS
)

if not image_paths:
    raise ValueError("No real images found in image_test.")

print("Number of images:", len(image_paths))


# ============================================================
# 3. HSV ANALYSIS
# ============================================================

statistics = []

fig, axes = plt.subplots(
    len(image_paths),
    3,
    figsize=(15, 4 * len(image_paths))
)

for image_index, image_path in enumerate(image_paths):

    # Load image
    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise ValueError(f"Unable to load: {image_path}")

    # BGR -> RGB
    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    # RGB -> HSV
    image_hsv = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2HSV
    )

    # Extract HSV channels
    hue = image_hsv[:, :, 0]
    saturation = image_hsv[:, :, 1]
    value = image_hsv[:, :, 2]

    channels = [hue, saturation, value]

    # Current white threshold
    white_mask = cv2.inRange(
        image_hsv,
        LOWER_WHITE,
        UPPER_WHITE
    )

    white_ratio = float(
        np.mean(white_mask > 0)
    )

    print(f"\n========== {image_path.name} ==========")

    print("Original dimensions:", image_rgb.shape)
    print("Current white threshold ratio:", f"{white_ratio:.4%}")

    for channel_name, channel in zip(
        CHANNEL_NAMES,
        channels
    ):

        channel_statistics = {
            "image": image_path.name,
            "channel": channel_name,
            "mean": float(np.mean(channel)),
            "std": float(np.std(channel)),
            "min": int(np.min(channel)),
            "p10": float(np.percentile(channel, 10)),
            "p25": float(np.percentile(channel, 25)),
            "median": float(np.median(channel)),
            "p75": float(np.percentile(channel, 75)),
            "p90": float(np.percentile(channel, 90)),
            "max": int(np.max(channel))
        }

        statistics.append(channel_statistics)

        print(
            f"{channel_name}: "
            f"mean={channel_statistics['mean']:.2f}, "
            f"std={channel_statistics['std']:.2f}, "
            f"p10={channel_statistics['p10']:.2f}, "
            f"median={channel_statistics['median']:.2f}, "
            f"p90={channel_statistics['p90']:.2f}"
        )

    # HSV histograms
    for channel_index, (channel_name, channel) in enumerate(
        zip(CHANNEL_NAMES, channels)
    ):

        axes[image_index, channel_index].hist(
            channel.ravel(),
            bins=50,
            density=True
        )

        axes[image_index, channel_index].set_title(
            f"{image_path.name} - {channel_name}"
        )

        axes[image_index, channel_index].set_xlabel(
            channel_name
        )

        axes[image_index, channel_index].set_ylabel(
            "Density"
        )

        axes[image_index, channel_index].grid(alpha=0.2)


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
# 5. SAVE HISTOGRAMS
# ============================================================

plt.tight_layout()

histogram_path = (
    OUTPUT_DIR / "real_images_hsv_distributions.png"
)

plt.savefig(
    histogram_path,
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 6. FINAL SUMMARY
# ============================================================

print("\n========== ANALYSIS COMPLETED ==========")
print("Statistics:", STATS_FILE)
print("Histograms:", histogram_path)
