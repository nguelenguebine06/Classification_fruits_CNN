
from config.paths import SPLIT_MANIFEST, BASELINE_MODEL_PATH, BASELINE_HISTORY_PATH
from config.experiment import BASELINE_CONFIG

from src.fruit_cnn.data.dataset import (
    load_manifests,
    create_dataset,
)

from src.fruit_cnn.models.cnn import build_baseline_cnn

from src.fruit_cnn.training.compile import compile_model
from src.fruit_cnn.training.callbacks import create_callbacks
from src.fruit_cnn.training.trainer import train_model


def main():
    print("========== BASELINE CNN TRAINING ==========")

    # 1. Load manifest
    df = load_manifests(SPLIT_MANIFEST)

    print("Manifest loaded:", len(df), "images")

    # 2. Create datasets
    train_dataset = create_dataset(df, "train")
    validation_dataset = create_dataset(df, "validation")

    print("Training and validation datasets created.")

    # 3. Build model
    model = build_baseline_cnn()

    print("Model parameters:", model.count_params())

    # 4. Compile model
    model = compile_model(
        model,
        learning_rate=BASELINE_CONFIG["learning_rate"]
    )

    # 5. Create callbacks
    callbacks = create_callbacks(
        checkpoint_path=BASELINE_MODEL_PATH,
        patience=BASELINE_CONFIG["patience"]
    )

    # 6. Train model
    train_model(
        model=model,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        callbacks=callbacks,
        epochs=BASELINE_CONFIG["epochs"],
        history_path=BASELINE_HISTORY_PATH
    )

    print("\nBaseline training completed.")
    print("Best model:", BASELINE_MODEL_PATH)


if __name__ == "__main__":
    main()
