
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


# 1. PROJECT CONFIGURATION
PROJECT_DIR = Path(__file__).resolve().parent

MANIFEST_FILE = (
    PROJECT_DIR / "data" / "dataset_manifest_split.csv"
)


# 2. IMAGE LOADING
def load_image(image_path: str) -> np.ndarray:

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(
            f"Unable to load image: {image_path}"
        )

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    return image_rgb


# 3. IMAGE NORMALIZATION
def normalize_image(image: np.ndarray) -> np.ndarray:

    image_float = image.astype(np.float32)

    image_normalized = image_float / 255.0

    return image_normalized


# 4. MAIN
def main():

    if not MANIFEST_FILE.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_FILE}"
        )

    df = pd.read_csv(MANIFEST_FILE)

    # Select one training image
    sample = df[df["split"] == "train"].iloc[0]

    image_path = sample["image_path"]

    # Load RGB image
    image_rgb = load_image(image_path)

    # Normalize image
    image_normalized = normalize_image(image_rgb)

    print("========== ORIGINAL IMAGE ==========")
    print(f"Shape: {image_rgb.shape}")
    print(f"Data type: {image_rgb.dtype}")
    print(f"Minimum value: {image_rgb.min()}")
    print(f"Maximum value: {image_rgb.max()}")

    print("\n========== NORMALIZED IMAGE ==========")
    print(f"Shape: {image_normalized.shape}")
    print(f"Data type: {image_normalized.dtype}")
    print(f"Minimum value: {image_normalized.min():.4f}")
    print(f"Maximum value: {image_normalized.max():.4f}")

    # Additional checks
    assert image_normalized.dtype == np.float32
    assert image_normalized.min() >= 0.0
    assert image_normalized.max() <= 1.0
    assert image_normalized.shape == image_rgb.shape

    print("\nAll normalization checks passed.")


if __name__ == "__main__":
    main()
