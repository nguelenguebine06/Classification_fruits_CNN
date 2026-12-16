
from pathlib import Path

import cv2
import pandas as pd



# 1. PROJECT CONFIGURATION
PROJECT_DIR = Path(__file__).resolve().parent

MANIFEST_FILE = (
    PROJECT_DIR / "data" / "dataset_manifest_split.csv"
)


# 2. IMAGE LOADING
def load_image(image_path: str):
    """
    Load an image using OpenCV and convert BGR to RGB.

    Args:
        image_path: Path to the image.

    Returns:
        RGB image as a NumPy array.
    """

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


# 3. MAIN
def main():

    if not MANIFEST_FILE.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_FILE}"
        )

    df = pd.read_csv(MANIFEST_FILE)

    # Select one image from the training set
    sample = df[df["split"] == "train"].iloc[0]

    image_path = sample["image_path"]

    image_rgb = load_image(image_path)

    print("Image successfully loaded.")
    print(f"Image path: {image_path}")
    print(f"Class: {sample['class_name']}")
    print(f"Variety: {sample['variety_name']}")
    print(f"Array shape: {image_rgb.shape}")
    print(f"Data type: {image_rgb.dtype}")
    print(f"Minimum pixel value: {image_rgb.min()}")
    print(f"Maximum pixel value: {image_rgb.max()}")

    return image_rgb


if __name__ == "__main__":
    main()
