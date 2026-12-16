
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

IMAGE_PATH = IMAGE_TEST_DIR = (
    PROJECT_DIR / "image_test" / "test_pomme1.JPG"
)

MODEL_PATH = PROJECT_DIR / "models" / "baseline_best.keras"

OUTPUT_DIR = PROJECT_DIR / "graphiques"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "gradcam_test_pomme1.png"

CLASS_NAMES = ["Apple", "Banana", "Cherry"]

LAST_CONV_LAYER = "conv2d_3"


# ============================================================
# 2. IMPORT EXISTING PREPROCESSING FUNCTION
# ============================================================

PIPELINE_PATH = PROJECT_DIR / "16_build_tf_data_pipeline.py"

spec = spec_from_file_location(
    "data_pipeline",
    PIPELINE_PATH
)

data_pipeline = module_from_spec(spec)
spec.loader.exec_module(data_pipeline)

load_and_preprocess_image = (
    data_pipeline.load_and_preprocess_image
)


# ============================================================
# 3. CHECK INPUTS
# ============================================================

if not IMAGE_PATH.is_file():
    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )


# ============================================================
# 4. LOAD MODEL AND IMAGE
# ============================================================

print("\n========== LOADING MODEL ==========")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")

print("\n========== LOADING IMAGE ==========")

# Original image for visualization
original_image = cv2.imread(str(IMAGE_PATH))

if original_image is None:
    raise ValueError("Unable to load original image.")

original_image = cv2.cvtColor(
    original_image,
    cv2.COLOR_BGR2RGB
)

# Reuse existing preprocessing
image = load_and_preprocess_image(
    str(IMAGE_PATH).encode("utf-8")
)

image_batch = np.expand_dims(image, axis=0)


# ============================================================
# 5. MODEL PREDICTION
# ============================================================

probabilities = model.predict(
    image_batch,
    verbose=0
)[0]

predicted_index = int(np.argmax(probabilities))

predicted_class = CLASS_NAMES[predicted_index]

print("\n========== PREDICTION ==========")

for class_name, probability in zip(
    CLASS_NAMES,
    probabilities
):
    print(f"{class_name}: {probability:.4%}")

print("Predicted class:", predicted_class)



# ============================================================
# 6. BUILD GRAD-CAM MODEL
# ============================================================

last_conv_layer = model.get_layer(
    LAST_CONV_LAYER
)

grad_model = tf.keras.models.Model(
    inputs=model.inputs,
    outputs=[
        last_conv_layer.output,
        model.outputs[0]
    ]
)

# ============================================================
# 7. COMPUTE GRADIENTS
# ============================================================

with tf.GradientTape() as tape:

    conv_outputs, predictions = grad_model(
        image_batch,
        training=False
    )

    class_score = predictions[:, predicted_index]

gradients = tape.gradient(
    class_score,
    conv_outputs
)


# ============================================================
# 8. GENERATE GRAD-CAM
# ============================================================

pooled_gradients = tf.reduce_mean(
    gradients,
    axis=(0, 1, 2)
)

conv_outputs = conv_outputs[0]

heatmap = tf.reduce_sum(
    conv_outputs * pooled_gradients,
    axis=-1
)

heatmap = tf.maximum(heatmap, 0)

max_value = tf.reduce_max(heatmap)

heatmap = tf.math.divide_no_nan(
    heatmap,
    max_value
)

heatmap = heatmap.numpy()


# ============================================================
# 9. RESIZE AND OVERLAY HEATMAP
# ============================================================

heatmap_resized = cv2.resize(
    heatmap,
    (original_image.shape[1], original_image.shape[0])
)

heatmap_uint8 = np.uint8(
    255 * heatmap_resized
)

heatmap_colored = cv2.applyColorMap(
    heatmap_uint8,
    cv2.COLORMAP_JET
)

heatmap_colored = cv2.cvtColor(
    heatmap_colored,
    cv2.COLOR_BGR2RGB
)

overlay = cv2.addWeighted(
    original_image,
    0.60,
    heatmap_colored,
    0.40,
    0
)


# ============================================================
# 10. VISUALIZATION
# ============================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(18, 6)
)

axes[0].imshow(original_image)
axes[0].set_title("Original image")

axes[1].imshow(
    heatmap_resized,
    cmap="jet"
)
axes[1].set_title("Grad-CAM heatmap")

axes[2].imshow(overlay)
axes[2].set_title(
    f"Grad-CAM overlay\nPrediction: {predicted_class}"
)

for axis in axes:
    axis.axis("off")

plt.tight_layout()

plt.savefig(
    OUTPUT_FILE,
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("\n========== GRAD-CAM COMPLETED ==========")
print("Output:", OUTPUT_FILE)
