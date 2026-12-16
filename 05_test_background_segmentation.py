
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

RANDOM_SEED = 42
N_COLS = 3

np.random.seed(RANDOM_SEED)


# 2. RECUPERATION DES IMAGES
def get_class_folders(class_name):

    return sorted([
        folder
        for folder in DATASET_DIR.iterdir()
        if folder.is_dir()
        and folder.name.lower().startswith(
            class_name.lower()
        )
    ])


def get_one_image(folder):

    images = sorted([
        file
        for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    ])

    if not images:
        return None

    index = np.random.randint(len(images))

    return images[index]


# 3. SEGMENTATION DU FOND BLANC
def segment_white_background(image):

    # Conversion BGR vers HSV
    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    # Détection des pixels proches du blanc
    lower_white = np.array([0, 0, 220])
    upper_white = np.array([180, 45, 255])

    white_candidates = cv2.inRange(
        hsv,
        lower_white,
        upper_white
    )

    # Recherche des composantes connexes
    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            white_candidates,
            connectivity=8
        )
    )

    height, width = image.shape[:2]

    # Identifier les composantes blanches
    # connectées aux bords de l'image
    background_labels = set()

    border_labels = np.concatenate([
        labels[0, :],
        labels[-1, :],
        labels[:, 0],
        labels[:, -1]
    ])

    for label in np.unique(border_labels):
        if label != 0:
            background_labels.add(label)

    # Création du masque :
    # 0 = fond
    # 255 = premier plan
    mask = np.ones(
        (height, width),
        dtype=np.uint8
    ) * 255

    for label in background_labels:
        mask[labels == label] = 0

    # Fermeture morphologique pour réduire
    # les petits trous dans le masque
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Conservation de la plus grande
    # composante du premier plan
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


# 4. VISUALISATION DES MASQUES
for class_name in CLASSES:

    folders = get_class_folders(class_name)

    n_images = len(folders)

    fig, axes = plt.subplots(
        n_images,
        N_COLS,
        figsize=(10, n_images * 2.5),
        squeeze=False
    )

    fig.suptitle(
        f"Background Segmentation - {class_name}",
        fontsize=15
    )

    for row, folder in enumerate(folders):

        image_path = get_one_image(folder)

        if image_path is None:
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Image illisible : {image_path}")
            continue

        # Segmentation
        mask = segment_white_background(image)

        # Application du masque
        result = cv2.bitwise_and(
            image,
            image,
            mask=mask
        )

        # Conversion BGR vers RGB
        image_rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        result_rgb = cv2.cvtColor(
            result,
            cv2.COLOR_BGR2RGB
        )

        # Affichage image originale
        axes[row, 0].imshow(image_rgb)
        axes[row, 0].set_title(
            f"{folder.name} - Original",
            fontsize=8
        )

        # Affichage masque
        axes[row, 1].imshow(
            mask,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[row, 1].set_title("Mask", fontsize=8)

        # Affichage fruit extrait
        axes[row, 2].imshow(result_rgb)
        axes[row, 2].set_title(
            "Extracted fruit",
            fontsize=8
        )

        for ax in axes[row]:
            ax.axis("off")

        print(
            f"{folder.name:<30} "
            f"Mask coverage: "
            f"{np.count_nonzero(mask) / mask.size * 100:.2f}%"
        )

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    output_path = (
        OUTPUT_DIR
        / f"segmentation_{class_name.lower()}.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nGraphique sauvegardé : {output_path}")

    plt.show()
    plt.close(fig)
