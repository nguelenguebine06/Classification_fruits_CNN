
from pathlib import Path
import tensorflow as tf

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_DIR / "models" / "baseline_best.keras"
)

model = tf.keras.models.load_model(MODEL_PATH)

print("\n========== MODEL LAYERS ==========")

for index, layer in enumerate(model.layers):
    print(
        f"Index: {index} | "
        f"Name: {layer.name} | "
        f"Type: {layer.__class__.__name__} | "
        f"Output shape: {layer.output.shape}"
    )
