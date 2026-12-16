
import tensorflow as tf


# 1. MODEL CONFIGURATION
INPUT_SHAPE = (100, 100, 3)
NUM_CLASSES = 3

CLASS_NAMES = ["Apple", "Banana", "Cherry"]


# 2. CNN BASELINE ARCHITECTURE
def build_baseline_cnn():

    model = tf.keras.Sequential(
        [
            # Input
            tf.keras.layers.Input(
                shape=INPUT_SHAPE,
                name="input_layer"
            ),

            # Convolution block 1
            tf.keras.layers.Conv2D(
                filters=32,
                kernel_size=(3, 3),
                padding="same",
                activation="relu",
                name="conv2d_1"
            ),

            tf.keras.layers.MaxPooling2D(
                pool_size=(2, 2),
                name="maxpool_1"
            ),

            # Convolution block 2
            tf.keras.layers.Conv2D(
                filters=64,
                kernel_size=(3, 3),
                padding="same",
                activation="relu",
                name="conv2d_2"
            ),

            tf.keras.layers.MaxPooling2D(
                pool_size=(2, 2),
                name="maxpool_2"
            ),

            # Convolution block 3
            tf.keras.layers.Conv2D(
                filters=128,
                kernel_size=(3, 3),
                padding="same",
                activation="relu",
                name="conv2d_3"
            ),

            tf.keras.layers.MaxPooling2D(
                pool_size=(2, 2),
                name="maxpool_3"
            ),

            # Flatten
            tf.keras.layers.Flatten(
                name="flatten"
            ),

            # Fully connected layer
            tf.keras.layers.Dense(
                units=128,
                activation="relu",
                name="dense_128"
            ),

            # Output layer
            tf.keras.layers.Dense(
                units=NUM_CLASSES,
                activation="softmax",
                name="output"
            )
        ],
        name="baseline_cnn"
    )

    return model

# 3. MAIN
def main():

    model = build_baseline_cnn()

    print("\n========== CNN BASELINE SUMMARY ==========\n")

    model.summary()

    print("\n========== MODEL CONFIGURATION ==========")

    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
    print("Number of classes:", NUM_CLASSES)
    print("Class order:", CLASS_NAMES)

    print("\nTotal parameters:", model.count_params())


if __name__ == "__main__":
    main()
