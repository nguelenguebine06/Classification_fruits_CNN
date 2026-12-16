
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from importlib.util import spec_from_file_location, module_from_spec


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

IMAGE_TEST_DIR = PROJECT_DIR / "image_test"
MODEL_PATH = PROJECT_DIR / "models" / "baseline_best.keras"
OUTPUT_FILE = PROJECT_DIR / "models" / "resize_comparison.csv"

IMAGE_HEIGHT = 100
IMAGE_WIDTH = 100

CLASS_NAMES = ["Apple", "Banana", "Cherry"]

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
# 3. CHECK INPUTS AND LOAD MODEL
# ============================================================

if not IMAGE_TEST_DIR.is_dir():
    raise FileNotFoundError(IMAGE_TEST_DIR)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(MODEL_PATH)

image_paths = sorted(
    path for path in IMAGE_TEST_DIR.iterdir()
    if path.is_file()
    and path.suffix.lower() in SUPPORTED_EXTENSIONS
)

if not image_paths:
    raise ValueError("No images found.")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")
print("Input shape:", model.input_shape)


# ============================================================
# 4. COMPARE BOTH RESIZE METHODS
# ============================================================

results = []

for image_path in image_paths:

    # --------------------------------------------------------
    # A. DIRECT RESIZE
    # --------------------------------------------------------

    image_direct = load_and_preprocess_image(
        str(image_path).encode("utf-8")
    )

    direct_batch = np.expand_dims(
        image_direct,
        axis=0
    )

    direct_scores = model.predict(
        direct_batch,
        verbose=0
    )[0]

    direct_index = int(np.argmax(direct_scores))


    # --------------------------------------------------------
    # B. ASPECT RATIO PRESERVATION + WHITE PADDING
    # --------------------------------------------------------

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Unable to load: {image_path}")

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    original_height, original_width = image.shape[:2]

    scale = min(
        IMAGE_WIDTH / original_width,
        IMAGE_HEIGHT / original_height
    )

    new_width = int(round(original_width * scale))
    new_height = int(round(original_height * scale))

    resized_image = cv2.resize(
        image,
        (new_width, new_height)
    )

    padded_image = np.full(
        (IMAGE_HEIGHT, IMAGE_WIDTH, 3),
        255,
        dtype=np.uint8
    )

    x_offset = (IMAGE_WIDTH - new_width) // 2
    y_offset = (IMAGE_HEIGHT - new_height) // 2

    padded_image[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized_image

    padded_image = padded_image.astype(np.float32)
    padded_image /= 255.0

    padded_batch = np.expand_dims(
        padded_image,
        axis=0
    )

    padded_scores = model.predict(
        padded_batch,
        verbose=0
    )[0]

    padded_index = int(np.argmax(padded_scores))


    # --------------------------------------------------------
    # C. STORE RESULTS
    # --------------------------------------------------------

    results.append({
        "image": image_path.name,
        "original_width": original_width,
        "original_height": original_height,
        "direct_prediction": CLASS_NAMES[direct_index],
        "direct_confidence": float(direct_scores[direct_index]),
        "direct_apple_score": float(direct_scores[0]),
        "padded_prediction": CLASS_NAMES[padded_index],
        "padded_confidence": float(padded_scores[padded_index]),
        "padded_apple_score": float(padded_scores[0]),
        "prediction_changed": direct_index != padded_index
    })

    print(f"\nImage: {image_path.name}")
    print(
        f"Direct resize: {CLASS_NAMES[direct_index]} "
        f"({direct_scores[direct_index]:.4%})"
    )
    print(
        f"Aspect ratio: {CLASS_NAMES[padded_index]} "
        f"({padded_scores[padded_index]:.4%})"
    )


# ============================================================
# 5. SAVE COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n========== COMPARISON SUMMARY ==========")
print(results_df.to_string(index=False))

print("\nResults saved to:", OUTPUT_FILE)
