
import tensorflow as tf

from config.experiment import BASELINE_CONFIG


def create_callbacks(
    checkpoint_path,
    patience: int = BASELINE_CONFIG["patience"]
) -> list:
    """
    Create training callbacks:
    - EarlyStopping
    - ModelCheckpoint
    """

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
        verbose=1
    )

    model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(checkpoint_path),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

    return [
        early_stopping,
        model_checkpoint
    ]
