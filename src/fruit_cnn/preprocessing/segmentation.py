
import cv2
import numpy as np


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """
    Keep only the largest connected foreground component.

    Preserves the binary scale of the input mask:
    - 0/1   -> 0/1
    - 0/255 -> 0/255
    """
    if mask is None or mask.size == 0:
        raise ValueError("The input mask is empty.")

    foreground = (mask > 0).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        foreground,
        connectivity=8
    )

    if num_labels <= 1:
        return np.zeros_like(foreground)

    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    foreground_value = 255 if np.max(mask) > 1 else 1

    return (labels == largest_label).astype(np.uint8) * foreground_value


def close_mask(mask: np.ndarray) -> np.ndarray:
    """
    Apply morphological closing with a 3x3 elliptical kernel.
    """
    if mask is None or mask.size == 0:
        raise ValueError("The input mask is empty.")

    mask = mask.astype(np.uint8)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    return cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )


def segment_hsv(image_bgr: np.ndarray) -> np.ndarray:
    """
    Segment the fruit using HSV white-background detection.

    Returns a binary foreground mask with values 0 and 1.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("The input image is empty.")

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    lower_white = np.array([0, 0, 220])
    upper_white = np.array([180, 45, 255])

    white_mask = cv2.inRange(
        hsv,
        lower_white,
        upper_white
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (white_mask > 0).astype(np.uint8),
        connectivity=8
    )

    background_mask = np.zeros_like(white_mask, dtype=np.uint8)

    height, width = white_mask.shape

    for label in range(1, num_labels):
        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        w = stats[label, cv2.CC_STAT_WIDTH]
        h = stats[label, cv2.CC_STAT_HEIGHT]

        touches_border = (
            x == 0 or
            y == 0 or
            x + w == width or
            y + h == height
        )

        if touches_border:
            background_mask[labels == label] = 1

    foreground_mask = (
        1 - background_mask
    ).astype(np.uint8)

    foreground_mask = close_mask(foreground_mask)
    foreground_mask = keep_largest_component(foreground_mask)

    return foreground_mask


def segment_white_background(
    image_bgr: np.ndarray,
    return_candidates: bool = False
):
    """
    Segment a white background using HSV thresholds and border connectivity.

    Returns:
        mask: uint8 foreground mask (0/255).
        white_candidates: optional uint8 white-pixel candidate mask (0/255).
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("The input image is empty.")

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    lower_white = np.array([0, 0, 220])
    upper_white = np.array([180, 45, 255])

    white_candidates = cv2.inRange(
        hsv,
        lower_white,
        upper_white
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (white_candidates > 0).astype(np.uint8),
        connectivity=8
    )

    background_mask = np.zeros_like(white_candidates)

    height, width = white_candidates.shape

    for label in range(1, num_labels):
        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        w = stats[label, cv2.CC_STAT_WIDTH]
        h = stats[label, cv2.CC_STAT_HEIGHT]

        touches_border = (
            x == 0 or
            y == 0 or
            x + w == width or
            y + h == height
        )

        if touches_border:
            background_mask[labels == label] = 255

    foreground_mask = cv2.bitwise_not(background_mask)

    foreground_mask = close_mask(foreground_mask)
    foreground_mask = keep_largest_component(foreground_mask)

    if return_candidates:
        return foreground_mask, white_candidates

    return foreground_mask


def segment_adaptive(image_bgr: np.ndarray) -> np.ndarray:
    """
    Segment the fruit using an adaptive LAB background estimation.

    Returns a binary foreground mask with values 0 and 1.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("The input image is empty.")

    border_width = 5
    distance_threshold = 18.0

    lab = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2LAB
    ).astype(np.float32)

    top = lab[:border_width, :, :].reshape(-1, 3)
    bottom = lab[-border_width:, :, :].reshape(-1, 3)
    left = lab[:, :border_width, :].reshape(-1, 3)
    right = lab[:, -border_width:, :].reshape(-1, 3)

    border_pixels = np.concatenate(
        [top, bottom, left, right],
        axis=0
    )

    background_color = np.median(
        border_pixels,
        axis=0
    )

    distance = np.linalg.norm(
        lab - background_color,
        axis=2
    )

    foreground_mask = (
        distance > distance_threshold
    ).astype(np.uint8)

    foreground_mask = close_mask(foreground_mask)
    foreground_mask = keep_largest_component(foreground_mask)

    return foreground_mask


def segment_adaptive_background(image_bgr: np.ndarray) -> np.ndarray:
    """
    Segment the fruit using LAB distance and border-connected
    background components.

    Returns a foreground mask with values 0 and 255.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("The input image is empty.")

    border_width = 5
    distance_threshold = 18.0

    lab = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2LAB
    ).astype(np.float32)

    top = lab[:border_width, :, :].reshape(-1, 3)
    bottom = lab[-border_width:, :, :].reshape(-1, 3)
    left = lab[:, :border_width, :].reshape(-1, 3)
    right = lab[:, -border_width:, :].reshape(-1, 3)

    border_pixels = np.concatenate(
        [top, bottom, left, right],
        axis=0
    )

    background_color = np.median(
        border_pixels,
        axis=0
    )

    distance = np.linalg.norm(
        lab - background_color,
        axis=2
    )

    foreground_candidates = (
        distance > distance_threshold
    ).astype(np.uint8)

    background_candidates = (
        foreground_candidates == 0
    ).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        background_candidates,
        connectivity=8
    )

    background_mask = np.zeros_like(
        background_candidates,
        dtype=np.uint8
    )

    height, width = background_candidates.shape

    for label in range(1, num_labels):
        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        w = stats[label, cv2.CC_STAT_WIDTH]
        h = stats[label, cv2.CC_STAT_HEIGHT]

        touches_border = (
            x == 0 or
            y == 0 or
            x + w == width or
            y + h == height
        )

        if touches_border:
            background_mask[labels == label] = 1

    foreground_mask = (
        1 - background_mask
    ).astype(np.uint8)

    foreground_mask = close_mask(foreground_mask)
    foreground_mask = keep_largest_component(foreground_mask)

    return foreground_mask * 255


def calculate_iou(
    mask_a: np.ndarray,
    mask_b: np.ndarray
) -> float:
    """
    Calculate the Intersection over Union (IoU) between two masks.

    Supports binary masks encoded as 0/1 or 0/255.
    Returns 1.0 when both masks are empty.
    """
    if mask_a is None or mask_b is None:
        raise ValueError("Masks cannot be None.")

    if mask_a.shape != mask_b.shape:
        raise ValueError("Masks must have the same shape.")

    binary_a = mask_a > 0
    binary_b = mask_b > 0

    intersection = np.logical_and(
        binary_a,
        binary_b
    ).sum()

    union = np.logical_or(
        binary_a,
        binary_b
    ).sum()

    if union == 0:
        return 1.0

    return float(intersection / union)
