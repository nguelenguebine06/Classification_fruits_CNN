
import tensorflow as tf
import numpy as np

from config.experiment import AUGMENTATION_CONFIG


BACKGROUND_COLORS = tf.constant(
    [
        [0.92, 0.90, 0.85],  # Beige
        [0.75, 0.78, 0.80],  # Grey
        [0.65, 0.78, 0.90],  # Light blue
        [0.70, 0.82, 0.68],  # Light green
        [0.91, 0.75, 0.79],  # Pale pink
        [0.72, 0.58, 0.43],  # Light brown
        [0.95, 0.95, 0.95],  # Off-white
        [0.45, 0.47, 0.50],  # Dark grey
    ],
    dtype=tf.float32
)



def build_geometric_augmentation(fill_value: float = 0.0) -> tf.keras.Sequential:
    """
    Build geometric data augmentation layers.

    Parameters
    ----------
    fill_value : float
        Pixel value used to fill empty areas created by transformations.
        E2 uses 1.0 and E3 uses 0.0.

    Returns
    -------
    tf.keras.Sequential
        Geometric augmentation pipeline.
    """
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip(
            mode="horizontal"
        ),
        tf.keras.layers.RandomRotation(
            factor=AUGMENTATION_CONFIG["rotation"],
            fill_mode="constant",
            fill_value=fill_value
        ),
        tf.keras.layers.RandomTranslation(
            height_factor=AUGMENTATION_CONFIG["translation"],
            width_factor=AUGMENTATION_CONFIG["translation"],
            fill_mode="constant",
            fill_value=fill_value
        ),
        tf.keras.layers.RandomZoom(
            height_factor=(-AUGMENTATION_CONFIG["zoom"],
                           AUGMENTATION_CONFIG["zoom"]),
            width_factor=(-AUGMENTATION_CONFIG["zoom"],
                          AUGMENTATION_CONFIG["zoom"]),
            fill_mode="constant",
            fill_value=fill_value
        )
    ])

GEOMETRIC_AUGMENTATION_E2 = build_geometric_augmentation(
    fill_value=1.0
)

GEOMETRIC_AUGMENTATION_E3 = build_geometric_augmentation(
    fill_value=0.0
)

def apply_background_replacement(
    image: tf.Tensor,
    mask: tf.Tensor
) -> tf.Tensor:
    """
    Replace the background using a randomly selected color.

    Parameters
    ----------
    image : tf.Tensor
        RGB image with values normalized between 0 and 1.
    mask : tf.Tensor
        Foreground mask with values 0 or 1.

    Returns
    -------
    tf.Tensor
        Image with a randomly colored background.
    """
    batch_size = tf.shape(image)[0]

    random_indices = tf.random.uniform(
        shape=(batch_size,),
        minval=0,
        maxval=len(BACKGROUND_COLORS),
        dtype=tf.int32
    )

    backgrounds = tf.gather(BACKGROUND_COLORS, random_indices)

    backgrounds = backgrounds[:, tf.newaxis, tf.newaxis, :]

    mask = tf.cast(mask > 0.5, tf.float32)
    mask = mask[..., tf.newaxis]

    return image * mask + backgrounds * (1.0 - mask)


def apply_photometric_augmentation(image: tf.Tensor) -> tf.Tensor:
    """
    Apply random brightness and contrast transformations.

    Parameters
    ----------
    image : tf.Tensor
        RGB image or batch of images normalized between 0 and 1.

    Returns
    -------
    tf.Tensor
        Photometrically augmented image.
    """
    image = tf.image.random_brightness(
        image,
        max_delta=AUGMENTATION_CONFIG["brightness"]
    )

    image = tf.image.random_contrast(
        image,
        lower=1.0 - AUGMENTATION_CONFIG["contrast"],
        upper=1.0 + AUGMENTATION_CONFIG["contrast"]
    )

    return tf.clip_by_value(image, 0.0, 1.0)

def apply_e2_augmentation(
    image: tf.Tensor,
    mask: tf.Tensor,
    label: tf.Tensor
) -> tuple:
    """
    Apply geometric and photometric augmentation (E2).
    """
    del mask

    image = GEOMETRIC_AUGMENTATION_E2(
        image,
        training=True
    )

    image = apply_photometric_augmentation(image)

    return image, label


def apply_e3_augmentation(
    image: tf.Tensor,
    mask: tf.Tensor,
    label: tf.Tensor
) -> tuple:
    """
    Apply geometric, photometric and background augmentation (E3).
    Image and mask receive identical geometric transformations.
    """
    combined = tf.concat(
        [image, mask[..., tf.newaxis]],
        axis=-1
    )

    combined = GEOMETRIC_AUGMENTATION_E3(
        combined,
        training=True
    )

    image = combined[..., :3]
    mask = combined[..., 3]

    image = apply_background_replacement(image, mask)

    image = apply_photometric_augmentation(image)

    return image, label
