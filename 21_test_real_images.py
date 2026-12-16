
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from importlib.util import spec_from_file_location, module_from_spec


PROJECT_DIR = Path(__file__).resolve().parent

IMAGE_TEST_DIR = PROJECT_DIR / "image_test"
MODEL_PATH = PROJECT_DIR / "models" / "baseline_best.keras"
OUTPUT_FILE = PROJECT_DIR / "models" / "real_images_predictions.csv"

CLASS_NAMES = ["Apple", "Banana", "Cherry"]



PIPELINE_PATH = PROJECT_DIR / "16_build_tf_data_pipeline.py"

spec = spec_from_file_location(
    "data_pipeline",
    PIPELINE_PATH
)

data_pipeline = module_from_spec(spec)
spec.loader.exec_module(data_pipeline)

load_and_preprocess_image = data_pipeline.load_and_preprocess_image


# 3. CHECK INPUTS
if not IMAGE_TEST_DIR.is_dir():
    raise FileNotFoundError(
        f"Image directory not found: {IMAGE_TEST_DIR}"
    )

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

image_paths = sorted(
    path for path in IMAGE_TEST_DIR.iterdir()
    if path.is_file()
    and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
)

if not image_paths:
    raise ValueError("No images found in image_test.")

# 4. LOAD MODEL
print("\n========== LOADING MODEL ==========")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")
print("Input shape:", model.input_shape)


# 5. REAL IMAGE PREDICTION
print("\n========== REAL IMAGE PREDICTIONS ==========")

results = []

for image_path in image_paths:

    # Reuse the existing preprocessing function
    image = load_and_preprocess_image(
        str(image_path).encode("utf-8")
    )

    # Add batch dimension
    image_batch = np.expand_dims(image, axis=0)

    # Prediction
    probabilities = model.predict(
        image_batch,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(probabilities))

    results.append({
        "image": image_path.name,
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "apple_score": float(probabilities[0]),
        "banana_score": float(probabilities[1]),
        "cherry_score": float(probabilities[2])
    })

    print(f"\nImage: {image_path.name}")
    print(f"Prediction: {CLASS_NAMES[predicted_index]}")
    print(f"Apple:  {probabilities[0]:.4%}")
    print(f"Banana: {probabilities[1]:.4%}")
    print(f"Cherry: {probabilities[2]:.4%}")

# 6. SAVE RESULTS
results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n========== TEST COMPLETED ==========")
print(results_df.to_string(index=False))
print(f"\nResults saved to: {OUTPUT_FILE}")
