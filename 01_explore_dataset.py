
from pathlib import Path

# Chemin vers le dataset
DATASET_DIR = Path(
    "fruits-360_100x100/fruits-360"
)

# Trois classes
CLASSES = ["Apple", "Banana", "Cherry"]

# Extensions des images
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def count_images(folder):
    """Compte les images dans un dossier."""
    return sum(
        1 for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    )


for split in ["Training", "Test"]:

    split_dir = DATASET_DIR / split

    print(f"\n{'=' * 45}")
    print(f"ENSEMBLE : {split}")
    print("=" * 45)

    for class_name in CLASSES:

        # Récupérer toutes les variétés de la classe
        folders = [
            folder for folder in split_dir.iterdir()
            if folder.is_dir()
            and folder.name.lower().startswith(
                class_name.lower()
            )
        ]

        total = 0

        print(f"\n{class_name} :")

        for folder in sorted(folders):
            count = count_images(folder)
            total += count

            print(f"  {folder.name:<30} {count:>5} images")

        print(f"  TOTAL {class_name} : {total} images")
