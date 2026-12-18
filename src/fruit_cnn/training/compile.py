
import tensorflow as tf

from config.settings import LEARNING_RATE


def compile_model(
    model: tf.keras.Model,
    learning_rate: float = LEARNING_RATE
) -> tf.keras.Model:
    """
    Compile a CNN model using the project's standard configuration.
    """

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=learning_rate
    )

    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"]
    )

    return model
