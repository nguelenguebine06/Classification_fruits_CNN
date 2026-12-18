
from config.paths import (
    HSV_MANIFEST,
    HSV_MODEL_PATH,
    HSV_HISTORY_PATH,
)

from config.experiment import HSV_CONFIG

from src.fruit_cnn.data.dataset import (
    load_manifests,
    create_dataset,
)

from src.fruit_cnn.models.cnn import build_baseline_cnn

from src.fruit_cnn.training.compile import compile_model
from src.fruit_cnn.training.callbacks import create_callbacks
from src.fruit_cnn.training.trainer import train_model


def main():
    print("========== HSV CNN TRAINING ==========")

    # 1. Load HSV manifest
    df = load_manifests(HSV_MANIFEST)

    print("HSV manifest loaded:", len(df), "images")

    # 2. Create datasets
    train_dataset = create_dataset(df, "train")
    validation_dataset = create_dataset(df, "validation")

    print("HSV training and validation datasets created.")

    # 3. Build model
    model = build_baseline_cnn()

    print("Model parameters:", model.count_params())

    # 4. Compile model
    model = compile_model(
        model,
        learning_rate=HSV_CONFIG["learning_rate"]
    )

    # 5. Create callbacks
    callbacks = create_callbacks(
        checkpoint_path=HSV_MODEL_PATH,
        patience=HSV_CONFIG["patience"]
    )

    # 6. Train model
    train_model(
        model=model,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        callbacks=callbacks,
        epochs=HSV_CONFIG["epochs"],
        history_path=HSV_HISTORY_PATH
    )

    print("\nHSV training completed.")
    print("Best model:", HSV_MODEL_PATH)


if __name__ == "__main__":
    main()
