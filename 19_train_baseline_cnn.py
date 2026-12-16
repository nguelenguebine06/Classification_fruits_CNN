
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
import time

import pandas as pd
import tensorflow as tf


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_PATH = MODEL_DIR / "baseline_training_history.csv"

MAX_EPOCHS = 30


# ============================================================
# 2. DYNAMIC MODULE LOADER
# ============================================================

def load_module(script_name, module_name):
    script_path = PROJECT_DIR / script_name

    spec = spec_from_file_location(module_name, script_path)

    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {script_name}")

    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


# ============================================================
# 3. LOAD DATA PIPELINE
# ============================================================

def load_datasets():

    print("\n========== LOADING DATASETS ==========")

    data_module = load_module(
        "16_build_tf_data_pipeline.py",
        "tf_data_pipeline"
    )

    manifests = data_module.load_manifests()

    train_dataset = data_module.create_dataset(
        manifests["train"], "train"
    )

    validation_dataset = data_module.create_dataset(
        manifests["validation"], "validation"
    )

    test_dataset = data_module.create_dataset(
        manifests["test"], "test"
    )

    print("Training dataset loaded.")
    print("Validation dataset loaded.")
    print("Test dataset loaded.")

    return train_dataset, validation_dataset, test_dataset


# ============================================================
# 4. LOAD MODEL AND COMPILATION FUNCTIONS
# ============================================================

def prepare_model():

    print("\n========== BUILDING BASELINE CNN ==========")

    training_module = load_module(
        "18_compile_baseline_cnn.py",
        "baseline_compilation"
    )

    build_baseline_cnn = training_module.load_model_builder

    model_builder = build_baseline_cnn()
    model = model_builder()

    print("\n========== COMPILING MODEL ==========")

    model = training_module.compile_model(model)

    callbacks = training_module.create_callbacks()

    return model, callbacks


# ============================================================
# 5. TRAINING
# ============================================================

def train_model(
    model,
    train_dataset,
    validation_dataset,
    callbacks
):

    print("\n========== STARTING TRAINING ==========")

    start_time = time.perf_counter()

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=MAX_EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    elapsed_time = time.perf_counter() - start_time

    print("\n========== TRAINING COMPLETED ==========")
    print(f"Training time: {elapsed_time / 60:.2f} minutes")
    print(f"Epochs completed: {len(history.history['loss'])}")

    return history


# ============================================================
# 6. SAVE TRAINING HISTORY
# ============================================================

def save_training_history(history):

    history_df = pd.DataFrame(history.history)

    history_df.insert(
        0,
        "epoch",
        range(1, len(history_df) + 1)
    )

    history_df.to_csv(HISTORY_PATH, index=False)

    print("\n========== HISTORY SAVED ==========")
    print(f"File: {HISTORY_PATH}")

    print("\nTraining history:")
    print(history_df.to_string(index=False))


# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("Predictive Fruit Classification - CNN Baseline")

    # Load datasets
    train_dataset, validation_dataset, test_dataset = load_datasets()

    # Build and compile model
    model, callbacks = prepare_model()

    print("\nTotal parameters:", model.count_params())

    # Train model
    history = train_model(
        model,
        train_dataset,
        validation_dataset,
        callbacks
    )

    # Save history
    save_training_history(history)

    print("\nBest model saved by ModelCheckpoint.")
    print("Test dataset has not been evaluated.")


if __name__ == "__main__":
    main()
