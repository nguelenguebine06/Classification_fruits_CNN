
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


# RECUPERATION DES VARIETES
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


# 3. CALCUL DES HISTOGRAMMES
def calculate_rgb_histograms(image_paths):

    # Histogrammes cumulatifs BGR
    histograms = np.zeros(
        (3, N_BINS),
        dtype=np.float64
    )

    valid_images = 0

    for image_path in image_paths:

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Image illisible : {image_path}")
            continue

        # OpenCV utilise BGR :
        # Canal 2 = Rouge
        # Canal 1 = Vert
        # Canal 0 = Bleu

        for channel in range(3):

            hist = cv2.calcHist(
                [image],
                [channel],
                None,
                [N_BINS],
                [0, 256]
            )

            histograms[channel] += hist.flatten()

        valid_images += 1

    if valid_images == 0:
        raise ValueError("Aucune image valide.")

    # Normalisation des histogrammes
    for channel in range(3):

        total = histograms[channel].sum()

        if total > 0:
            histograms[channel] /= total

    return histograms, valid_images


# 4. VISUALISATION PAR VARIETE
for class_name in CLASSES:

    folders = get_class_folders(class_name)

    n_varieties = len(folders)
    n_rows = math.ceil(n_varieties / N_COLS)

    fig, axes = plt.subplots(
        n_rows,
        N_COLS,
        figsize=(18, n_rows * 3),
        squeeze=False
    )

    fig.suptitle(
        f"RGB Histograms - {class_name} varieties",
        fontsize=16
    )

    for index, folder in enumerate(folders):

        row = index // N_COLS
        col = index % N_COLS

        ax = axes[row, col]

        image_paths = get_images(folder)

        histograms, valid_images = (
            calculate_rgb_histograms(image_paths)
        )

        # Affichage des trois canaux
        ax.plot(histograms[2], label="Red")
        ax.plot(histograms[1], label="Green")
        ax.plot(histograms[0], label="Blue")

        ax.set_title(
            f"{folder.name}\n"
            f"{valid_images} images",
            fontsize=8
        )

        ax.set_xlim(0, 255)
        ax.set_xlabel("Pixel intensity", fontsize=7)
        ax.set_ylabel("Relative frequency", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.2)

        print(
            f"{folder.name:<30} "
            f"{valid_images} images analysées"
        )

    # Masquer les graphiques inutilisés
    for index in range(n_varieties, n_rows * N_COLS):

        row = index // N_COLS
        col = index % N_COLS

        axes[row, col].axis("off")

    # Légende commune
    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper right"
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    output_path = (
        OUTPUT_DIR
        / f"histograms_{class_name.lower()}.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nGraphique enregistré : {output_path}\n")

    plt.show()
    plt.close(fig)
