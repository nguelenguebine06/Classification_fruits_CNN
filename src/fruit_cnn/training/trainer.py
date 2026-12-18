
import time

import pandas as pd
import tensorflow as tf


def train_model(
    model: tf.keras.Model,
    train_dataset: tf.data.Dataset,
    validation_dataset: tf.data.Dataset,
    callbacks: list,
    epochs: int,
    history_path=None,
):
    """
    Train a CNN model and optionally save its training history.

    The test dataset is deliberately excluded.
    """

    print("\n========== STARTING TRAINING ==========")

    start_time = time.perf_counter()

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    elapsed_time = time.perf_counter() - start_time

    print("\n========== TRAINING COMPLETED ==========")
    print(f"Training time: {elapsed_time / 60:.2f} minutes")
    print(f"Epochs completed: {len(history.history['loss'])}")

    if history_path is not None:
        history_df = pd.DataFrame(history.history)

        history_df.insert(
            0,
            "epoch",
            range(1, len(history_df) + 1)
        )

        history_path = str(history_path)

        from pathlib import Path

        output_path = Path(history_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        history_df.to_csv(
            output_path,
            index=False
        )

        print(f"Training history saved: {output_path}")

    return history
