
from pathlib import Path
import math

import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. CONFIGURATION
PROJECT_DIR = Path(__file__).resolve().parent

DATASET_DIR = (
    PROJECT_DIR
    / "fruits-360_100x100"
    / "fruits-360"
    / "Training"
)

OUTPUT_DIR = PROJECT_DIR / "graphiques"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["Apple", "Banana", "Cherry"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

N_BINS = 256
N_COLS = 5

# 2. RECUPERATION DES VARIETES
def get_class_folders(class_name):

    return sorted([
        folder
        for folder in DATASET_DIR.iterdir()
        if folder.is_dir()
        and folder.name.lower().startswith(
            class_name.lower()
        )
    ])


def get_images(folder):

    return sorted([
        file
        for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    ])


# 3. SEGMENTATION DU FOND BLANC
def segment_white_background(image):

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    lower_white = np.array([0, 0, 220])
    upper_white = np.array([180, 45, 255])

    white_candidates = cv2.inRange(
        hsv,
        lower_white,
        upper_white
    )

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            white_candidates,
            connectivity=8
        )
    )

    height, width = image.shape[:2]

    border_labels = np.concatenate([
        labels[0, :],
        labels[-1, :],
        labels[:, 0],
        labels[:, -1]
    ])

    background_labels = np.unique(border_labels)
    background_labels = background_labels[
        background_labels != 0
    ]

    mask = np.ones(
        (height, width),
        dtype=np.uint8
    ) * 255

    for label in background_labels:
        mask[labels == label] = 0

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    if num_labels > 1:

        largest_label = 1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )

        mask = np.where(
            labels == largest_label,
            255,
            0
        ).astype(np.uint8)

    return mask


# 4. CALCUL DES HISTOGRAMMES
def calculate_histograms(image_paths):

    hist_original = np.zeros(
        (3, N_BINS),
        dtype=np.float64
    )

    hist_masked = np.zeros(
        (3, N_BINS),
        dtype=np.float64
    )

    valid_images = 0
    masked_pixels = 0

    for image_path in image_paths:

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Image illisible : {image_path}")
            continue

        # Création du masque
        mask = segment_white_background(image)

        # Histogrammes par canal
        for channel in range(3):

            # Histogramme de l'image originale
            original_hist = cv2.calcHist(
                [image],
                [channel],
                None,
                [N_BINS],
                [0, 256]
            )

            # Histogramme des pixels du fruit
            masked_hist = cv2.calcHist(
                [image],
                [channel],
                mask,
                [N_BINS],
                [0, 256]
            )

            hist_original[channel] += (
                original_hist.flatten()
            )

            hist_masked[channel] += (
                masked_hist.flatten()
            )

        masked_pixels += np.count_nonzero(mask)
        valid_images += 1

    if valid_images == 0 or masked_pixels == 0:
        raise ValueError(
            "Aucune image valide ou aucun pixel segmenté."
        )

    # Normalisation indépendante
    for channel in range(3):

        hist_original[channel] /= (
            hist_original[channel].sum()
        )

        hist_masked[channel] /= (
            hist_masked[channel].sum()
        )

    return (
        hist_original,
        hist_masked,
        valid_images,
        masked_pixels
    )


# 5. VISUALISATION COMPARATIVE
CHANNELS = [
    (2, "Red", "red"),
    (1, "Green", "green"),
    (0, "Blue", "blue")
]

for class_name in CLASSES:

    folders = get_class_folders(class_name)

    n_varieties = len(folders)
    n_rows = math.ceil(n_varieties / N_COLS)

    fig, axes = plt.subplots(
        n_rows,
        N_COLS,
        figsize=(20, n_rows * 3),
        squeeze=False
    )

    fig.suptitle(
        f"RGB Histogram Comparison - {class_name}",
        fontsize=16
    )

    for index, folder in enumerate(folders):

        row = index // N_COLS
        col = index % N_COLS

        ax = axes[row, col]

        image_paths = get_images(folder)

        (
            hist_original,
            hist_masked,
            valid_images,
            masked_pixels
        ) = calculate_histograms(image_paths)

        # Courbes originales : lignes continues
        # Courbes segmentées : lignes pointillées
        for channel, channel_name, color in CHANNELS:

            ax.plot(
                hist_original[channel],
                color=color,
                linestyle="-",
                linewidth=1.2,
                label=f"{channel_name} original"
            )

            ax.plot(
                hist_masked[channel],
                color=color,
                linestyle="--",
                linewidth=1.2,
                label=f"{channel_name} masked"
            )

        ax.set_title(
            f"{folder.name}\n{valid_images} images",
            fontsize=8
        )

        ax.set_xlim(0, 255)
        ax.set_xlabel("Pixel intensity", fontsize=7)
        ax.set_ylabel("Relative frequency", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.2)

        print(
            f"{folder.name:<30} "
            f"{valid_images} images | "
            f"{masked_pixels} pixels fruit"
        )

    # Masquer les cellules inutilisées
    for index in range(n_varieties, n_rows * N_COLS):

        row = index // N_COLS
        col = index % N_COLS

        axes[row, col].axis("off")

    # Légende commune
    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper right",
        fontsize=8
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    output_path = (
        OUTPUT_DIR
        / f"histograms_comparison_{class_name.lower()}.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(
        f"\nGraphique sauvegardé : {output_path}\n"
    )

    plt.show()
    plt.close(fig)
