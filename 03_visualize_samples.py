
from pathlib import Path
import random
import math

import cv2
import matplotlib.pyplot as plt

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

RANDOM_SEED = 42
N_COLS = 5

random.seed(RANDOM_SEED)


#récupérer les images
def get_class_folders(class_name):

    return sorted([
        folder
        for folder in DATASET_DIR.iterdir()
        if folder.is_dir()
        and folder.name.lower().startswith(
            class_name.lower()
        )
    ])


def get_one_image_per_folder(folder):

    images = [
        file
        for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if not images:
        return None

    return random.choice(images)


#visualisation par classe
for class_name in CLASSES:

    folders = get_class_folders(class_name)

    n_images = len(folders)
    n_rows = math.ceil(n_images / N_COLS)

    fig, axes = plt.subplots(
        n_rows,
        N_COLS,
        figsize=(15, n_rows * 2.5),
        squeeze=False
    )

    fig.suptitle(
        f"Visualisation globale - {class_name}",
        fontsize=16
    )

    for index, folder in enumerate(folders):

        row = index // N_COLS
        col = index % N_COLS

        ax = axes[row, col]

        image_path = get_one_image_per_folder(folder)

        if image_path is None:
            ax.set_visible(False)
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            ax.set_visible(False)
            print(f"Image illisible : {image_path}")
            continue

        image_rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        ax.imshow(image_rgb)

        ax.set_title(folder.name, fontsize=8)
        ax.axis("off")

        height, width, channels = image.shape

        print(
            f"{folder.name:<30} "
            f"{width}x{height} | "
            f"{channels} canaux | "
            f"{image.dtype}"
        )

    # Masquer les cellules inutilisées
    for index in range(n_images, n_rows * N_COLS):
        row = index // N_COLS
        col = index % N_COLS
        axes[row, col].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    output_path = (
        OUTPUT_DIR / f"varieties_{class_name.lower()}.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nGraphique enregistré : {output_path}")

    plt.show()
    plt.close(fig)
