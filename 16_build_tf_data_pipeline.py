
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf


# 1. PROJECT CONFIGURATION
PROJECT_DIR = Path(__file__).resolve().parent

MANIFEST_FILE = (
    PROJECT_DIR / "data" / "dataset_manifest_split.csv"
)

IMAGE_HEIGHT = 100
IMAGE_WIDTH = 100
CHANNELS = 3

BATCH_SIZE = 32
RANDOM_STATE = 42
NUM_PARALLEL_CALLS = 2

CLASS_NAMES = ["Apple", "Banana", "Cherry"]

LABEL_MAP = {
    class_name: index
    for index, class_name in enumerate(CLASS_NAMES)
}


# 2. IMAGE LOADING AND PREPROCESSING
def load_and_preprocess_image(image_path):
    """
    Load an image with OpenCV, convert BGR to RGB,
    convert to float32 and normalize pixels to [0, 1].
    """

    # Convert TensorFlow byte string to Python string
    image_path = image_path.decode("utf-8")

    # Load image with OpenCV
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(
            f"Unable to load image: {image_path}"
        )

    # BGR to RGB
    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # Resize to model input dimensions
    image = cv2.resize(
        image,
        (IMAGE_WIDTH, IMAGE_HEIGHT)
    )

    # uint8 to float32
    image = image.astype(np.float32)

    # Normalization
    image /= 255.0

    return image


# 3. TENSORFLOW PREPROCESSING FUNCTION
def preprocess_with_tensorflow(image_path, label):

    image = tf.numpy_function(
        func=load_and_preprocess_image,
        inp=[image_path],
        Tout=tf.float32
    )

    # Restore static image dimensions
    image.set_shape(
        (IMAGE_HEIGHT, IMAGE_WIDTH, CHANNELS)
    )

    label = tf.cast(label, tf.int32)

    return image, label


# 4. DATASET CREATION
def create_dataset(df, split_name):

    image_paths = df["image_path"].to_numpy(
        dtype=str
    )

    labels = df["class_name"].map(
        LABEL_MAP
    ).to_numpy(dtype=np.int32)

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    # Shuffle only the training dataset
    if split_name == "train":

        dataset = dataset.shuffle(
            buffer_size=len(df),
            seed=RANDOM_STATE,
            reshuffle_each_iteration=True
        )

    # Load and preprocess images
    dataset = dataset.map(
        preprocess_with_tensorflow,
        num_parallel_calls=NUM_PARALLEL_CALLS
    )

    # Group images into batches
    dataset = dataset.batch(
        BATCH_SIZE,
        drop_remainder=False
    )

    # Prepare one batch ahead
    dataset = dataset.prefetch(1)

    return dataset

# 5. DATASET LOADING
def load_manifests():

    if not MANIFEST_FILE.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_FILE}"
        )

    df = pd.read_csv(MANIFEST_FILE)

    expected_splits = {
        "train",
        "validation",
        "test"
    }

    if set(df["split"].unique()) != expected_splits:
        raise ValueError(
            "Unexpected dataset partitions."
        )

    if not set(df["class_name"].unique()).issubset(
        set(CLASS_NAMES)
    ):
        raise ValueError(
            "Unexpected class found in manifest."
        )

    return {
        split: df[df["split"] == split].copy()
        for split in expected_splits
    }


# 6. PIPELINE VALIDATION
def inspect_batch(dataset, split_name):

    images, labels = next(iter(dataset))

    print(f"\n========== {split_name.upper()} ==========")

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)

    print("Image dtype:", images.dtype)
    print("Label dtype:", labels.dtype)

    print("Minimum pixel value:", float(tf.reduce_min(images)))
    print("Maximum pixel value:", float(tf.reduce_max(images)))

    print("Labels in batch:", tf.unique(labels)[0].numpy())

    # Validation checks
    assert images.shape[1:] == (
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        CHANNELS
    )

    assert images.dtype == tf.float32
    assert labels.dtype == tf.int32

    assert float(tf.reduce_min(images)) >= 0.0
    assert float(tf.reduce_max(images)) <= 1.0

    print("Batch validation successful.")

# 7. MAIN
def main():

    print("Loading dataset manifest...")

    manifests = load_manifests()

    print("\nDataset distribution:")

    for split_name, df in manifests.items():
        print(f"{split_name}: {len(df)} images")

    print("\nBuilding TensorFlow datasets...")

    train_dataset = create_dataset(
        manifests["train"],
        "train"
    )

    validation_dataset = create_dataset(
        manifests["validation"],
        "validation"
    )

    test_dataset = create_dataset(
        manifests["test"],
        "test"
    )

    print("\nTensorFlow datasets successfully created.")

    # Inspect one batch from each dataset
    inspect_batch(train_dataset, "train")
    inspect_batch(validation_dataset, "validation")
    inspect_batch(test_dataset, "test")

    print("\nAll pipeline checks passed.")

    return (
        train_dataset,
        validation_dataset,
        test_dataset
    )


if __name__ == "__main__":
    main()
