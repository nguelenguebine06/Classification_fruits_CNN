
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from importlib.util import spec_from_file_location, module_from_spec


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

IMAGE_TEST_DIR = PROJECT_DIR / "image_test"
MANIFEST_FILE = PROJECT_DIR / "data" / "dataset_manifest_split.csv"

OUTPUT_DIR = PROJECT_DIR / "graphiques"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STATS_FILE = PROJECT_DIR / "models" / "rgb_distribution_statistics.csv"

RANDOM_STATE = 42
SAMPLE_SIZE = 100

CLASS_NAME = "Apple"
SPLIT_NAME = "train"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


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
# 3. LOAD APPLE DATASET SAMPLE
# ============================================================

df = pd.read_csv(MANIFEST_FILE)

apple_train = df[
    (df["class_name"] == CLASS_NAME)
    & (df["split"] == SPLIT_NAME)
].copy()

if len(apple_train) < SAMPLE_SIZE:
    raise ValueError("Not enough Apple training images.")

apple_sample = apple_train.sample(
    n=SAMPLE_SIZE,
    random_state=RANDOM_STATE
)

print("Apple training images available:", len(apple_train))
print("Random sample selected:", len(apple_sample))


# ============================================================
# 4. LOAD REAL IMAGES
# ============================================================

real_image_paths = sorted(
    path for path in IMAGE_TEST_DIR.iterdir()
    if path.is_file()
    and path.suffix.lower() in SUPPORTED_EXTENSIONS
)

if not real_image_paths:
    raise ValueError("No real images found.")


# ============================================================
# 5. RGB DISTRIBUTION ANALYSIS
# ============================================================

groups = {
    "Fruits-360 Apple (n=100)": [],
    "Real Apple Photos (n=5)": []
}

# Dataset images
for image_path in apple_sample["image_path"]:

    image = load_and_preprocess_image(
        str(image_path).encode("utf-8")
    )

    groups["Fruits-360 Apple (n=100)"].append(image)


# Real photographs
for image_path in real_image_paths:

    image = load_and_preprocess_image(
        str(image_path).encode("utf-8")
    )

    groups["Real Apple Photos (n=5)"].append(image)


# ============================================================
# 6. COMPUTE STATISTICS
# ============================================================

statistics = []

for group_name, images in groups.items():

    images_array = np.stack(images)

    for channel_index, channel_name in enumerate(
        ["Red", "Green", "Blue"]
    ):

        channel_values = images_array[:, :, :, channel_index]

        statistics.append({
            "group": group_name,
            "channel": channel_name,
            "mean": float(np.mean(channel_values)),
            "std": float(np.std(channel_values)),
            "min": float(np.min(channel_values)),
            "max": float(np.max(channel_values))
        })

    # Near-white pixel ratio: all RGB channels >= 0.90
    near_white_mask = np.all(
        images_array >= 0.90,
        axis=-1
    )

    near_white_ratio = float(np.mean(near_white_mask))

    statistics.append({
        "group": group_name,
        "channel": "Near-white pixels",
        "mean": near_white_ratio,
        "std": np.nan,
        "min": np.nan,
        "max": np.nan
    })


stats_df = pd.DataFrame(statistics)

stats_df.to_csv(
    STATS_FILE,
    index=False
)


# ============================================================
# 7. DISPLAY STATISTICS
# ============================================================

print("\n========== RGB STATISTICS ==========")
print(stats_df.to_string(index=False))


# ============================================================
# 8. RGB HISTOGRAM COMPARISON
# ============================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(16, 5)
)

channel_names = ["Red", "Green", "Blue"]
channel_colors = ["red", "green", "blue"]

for channel_index, (channel_name, color) in enumerate(
    zip(channel_names, channel_colors)
):

    for group_name, images in groups.items():

        images_array = np.stack(images)

        values = images_array[:, :, :, channel_index].ravel()

        axes[channel_index].hist(
            values,
            bins=50,
            range=(0, 1),
            density=True,
            histtype="step",
            linewidth=1.8,
            label=group_name
        )

    axes[channel_index].set_title(
        f"{channel_name} channel"
    )

    axes[channel_index].set_xlabel(
        "Normalized intensity"
    )

    axes[channel_index].set_ylabel(
        "Density"
    )

    axes[channel_index].legend()
    axes[channel_index].grid(alpha=0.2)


plt.suptitle(
    "RGB Distribution: Fruits-360 vs Real Apple Photos",
    fontsize=14
)

plt.tight_layout()

histogram_path = OUTPUT_DIR / "rgb_distribution_comparison.png"

plt.savefig(
    histogram_path,
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n========== ANALYSIS COMPLETED ==========")
print("Statistics:", STATS_FILE)
print("Histograms:", histogram_path)
