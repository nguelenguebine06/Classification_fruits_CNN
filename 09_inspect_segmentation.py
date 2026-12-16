
from pathlib import Path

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

VARIETY = "Apple 23"

N_SAMPLES = 9
RANDOM_SEED = 42

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# 2. SEGMENTATION
def segment_white_background(image):

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_white = np.array([0, 0, 220])
    upper_white = np.array([180, 45, 255])

    white_candidates = cv2.inRange(
        hsv,
        lower_white,
        upper_white
    )

    _, labels, _, _ = cv2.connectedComponentsWithStats(
        white_candidates,
        connectivity=8
    )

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
        image.shape[:2],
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

    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    if len(stats) > 1:

        largest_label = 1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )

        mask = np.where(
            labels == largest_label,
            255,
            0
        ).astype(np.uint8)

    return mask

# 3. SELECTION DES IMAGES
variety_dir = DATASET_DIR / VARIETY

if not variety_dir.exists():
    raise FileNotFoundError(
        f"Dossier introuvable : {variety_dir}"
    )

image_paths = sorted([
    path
    for path in variety_dir.iterdir()
    if path.suffix.lower() in IMAGE_EXTENSIONS
])

if not image_paths:
    raise ValueError("Aucune image trouvée.")

rng = np.random.default_rng(RANDOM_SEED)

selected_indices = rng.choice(
    len(image_paths),
    size=min(N_SAMPLES, len(image_paths)),
    replace=False
)

selected_images = [
    image_paths[index]
    for index in selected_indices
]


# 4. VISUALISATION
fig, axes = plt.subplots(
    len(selected_images),
    3,
    figsize=(10, len(selected_images) * 2.5),
    squeeze=False
)

fig.suptitle(
    f"Segmentation Inspection - {VARIETY}",
    fontsize=16
)

for row, image_path in enumerate(selected_images):

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    mask = segment_white_background(image)

    extracted = cv2.bitwise_and(
        image,
        image,
        mask=mask
    )

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    extracted_rgb = cv2.cvtColor(
        extracted,
        cv2.COLOR_BGR2RGB
    )

    foreground_ratio = (
        np.count_nonzero(mask) / mask.size
    ) * 100

    # Image originale
    axes[row, 0].imshow(image_rgb)
    axes[row, 0].set_title(
        f"{image_path.name}\nOriginal",
        fontsize=8
    )

    # Masque
    axes[row, 1].imshow(
        mask,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[row, 1].set_title(
        f"Mask\n{foreground_ratio:.2f}%",
        fontsize=8
    )

    # Fruit extrait
    axes[row, 2].imshow(extracted_rgb)
    axes[row, 2].set_title(
        "Extracted fruit",
        fontsize=8
    )

    for ax in axes[row]:
        ax.axis("off")

plt.tight_layout(rect=[0, 0, 1, 0.97])

output_path = (
    OUTPUT_DIR
    / "inspection_segmentation_apple23.png"
)

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print(f"Graphique sauvegardé : {output_path}")

plt.show()
plt.close(fig)
