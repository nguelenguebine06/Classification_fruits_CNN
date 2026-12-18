
import cv2
import numpy as np

from config.settings import IMAGE_SIZE, IMAGE_CHANNELS
from src.fruit_cnn.preprocessing.segmentation import segment_hsv


def load_and_preprocess_image(image_path: str) -> np.ndarray:
    """
    Load and preprocess an image using OpenCV.

    Processing:
        1. Load image.
        2. Convert BGR to RGB.
        3. Resize to configured dimensions.
        4. Convert to float32.
        5. Normalize pixel values to [0, 1].

    Args:
        image_path: Path to the image.

    Returns:
        np.ndarray: Preprocessed RGB image.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Unable to load image: {image_path}"
        )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = cv2.resize(
        image,
        (IMAGE_SIZE[1], IMAGE_SIZE[0])
    )

    image = image.astype(np.float32) / 255.0

    expected_shape = (*IMAGE_SIZE, IMAGE_CHANNELS)

    if image.shape != expected_shape:
        raise ValueError(
            f"Unexpected image shape: {image.shape}. "
            f"Expected: {expected_shape}"
        )

    return image


def load_image_and_mask(image_path: str) -> tuple:
    """
    Load an image and generate its HSV foreground mask.

    Segmentation is performed before resizing to preserve
    the original segmentation behavior.

    Returns
    -------
    tuple
        RGB image normalized between 0 and 1,
        and foreground mask with values 0 or 1.
    """
    if isinstance(image_path, np.ndarray):
        image_path = image_path.item()

    if isinstance(image_path, (bytes, np.bytes_)):
        image_path = image_path.decode("utf-8")

    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise ValueError(f"Unable to load image: {image_path}")

    mask = segment_hsv(image_bgr)

    image_bgr = cv2.resize(
        image_bgr,
        (IMAGE_SIZE[1], IMAGE_SIZE[0]),
        interpolation=cv2.INTER_AREA
    )

    mask = cv2.resize(
        mask,
        (IMAGE_SIZE[1], IMAGE_SIZE[0]),
        interpolation=cv2.INTER_NEAREST
    )

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    image_rgb = image_rgb.astype(np.float32) / 255.0
    mask = mask.astype(np.float32)

    expected_image_shape = (*IMAGE_SIZE, IMAGE_CHANNELS)

    if image_rgb.shape != expected_image_shape:
        raise ValueError(
            f"Unexpected image shape: {image_rgb.shape}"
        )

    if mask.shape != IMAGE_SIZE:
        raise ValueError(
            f"Unexpected mask shape: {mask.shape}"
        )

    return image_rgb, mask
