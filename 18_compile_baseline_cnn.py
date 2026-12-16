
from pathlib import Path

import tensorflow as tf

from importlib.util import spec_from_file_location, module_from_spec


# 1. PROJECT CONFIGURATION
PROJECT_DIR = Path(__file__).resolve().parent

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "baseline_best.keras"

LEARNING_RATE = 0.001
MAX_EPOCHS = 30
PATIENCE = 5

# 2. LOAD CNN ARCHITECTURE
def load_model_builder():

    script_path = PROJECT_DIR / "17_build_baseline_cnn.py"

    spec = spec_from_file_location(
        "baseline_architecture",
        script_path
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            "Unable to load CNN architecture."
        )

    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.build_baseline_cnn

# 3. MODEL COMPILATION
def compile_model(model):

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    )

    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"]
    )

    return model


# 4. CALLBACKS CONFIGURATION
def create_callbacks():

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        restore_best_weights=True,
        verbose=1
    )

    model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(BEST_MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

    return [
        early_stopping,
        model_checkpoint
    ]


# 5. MAIN
def main():

    print("Building baseline CNN...")

    build_baseline_cnn = load_model_builder()

    model = build_baseline_cnn()

    print("\nCompiling model...")

    model = compile_model(model)

    callbacks = create_callbacks()

    print("\n========== COMPILED MODEL ==========")

    print("Optimizer:", model.optimizer.__class__.__name__)
    print("Learning rate:", float(
        model.optimizer.learning_rate.numpy()
    ))
    print("Loss:", model.loss)
    print("Metrics:", ["accuracy"])

    print("\n========== TRAINING CONFIGURATION ==========")

    print("Maximum epochs:", MAX_EPOCHS)
    print("EarlyStopping patience:", PATIENCE)
    print("Callbacks:", [
        callback.__class__.__name__
        for callback in callbacks
    ])

    print("Checkpoint path:", BEST_MODEL_PATH)

    print("\nTotal parameters:", model.count_params())

    print("\nModel compilation successful.")


if __name__ == "__main__":
    main()
