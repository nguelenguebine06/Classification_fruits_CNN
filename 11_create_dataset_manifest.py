
from pathlib import Path
import pandas as pd


# 1. PROJECT CONFIGURATION
PROJECT_DIR = Path(__file__).resolve().parent

DATASET_DIR = (
    PROJECT_DIR
    / "fruits-360_100x100"
    / "fruits-360"
)

OUTPUT_DIR = PROJECT_DIR / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "dataset_manifest.csv"

# Classes retenues pour notre projet
SELECTED_CLASSES = ["Apple", "Banana", "Cherry"]

# Extensions d'images acceptées
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# 2. DATASET SCANNING
def build_manifest():

    records = []

    splits = {
        "Training": "train",
        "Test": "test"
    }

    for folder_name, split_name in splits.items():

        split_dir = DATASET_DIR / folder_name

        if not split_dir.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {split_dir}"
            )

        for variety_dir in sorted(split_dir.iterdir()):

            if not variety_dir.is_dir():
                continue

            variety_name = variety_dir.name

            # Identification de la classe principale
            class_name = next(
                (
                    class_label
                    for class_label in SELECTED_CLASSES
                    if variety_name.startswith(class_label)
                ),
                None
            )

            if class_name is None:
                continue

            for image_path in variety_dir.iterdir():

                if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue

                records.append({
                    "image_path": str(image_path.resolve()),
                    "class_name": class_name,
                    "variety_name": variety_name,
                    "split": split_name
                })

    return pd.DataFrame(records)



# 3. MANIFEST GENERATION
def main():

    print("Scanning dataset...")

    df = build_manifest()

    if df.empty:
        raise ValueError("No images found for the selected classes.")

    df = df.sort_values(
        by=["split", "class_name", "variety_name", "image_path"]
    ).reset_index(drop=True)

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nManifest successfully generated.")
    print(f"Output: {OUTPUT_FILE}")

    print("\nTotal images:", len(df))

    print("\nImages per split:")
    print(df["split"].value_counts())

    print("\nImages per class:")
    print(df.groupby(["split", "class_name"]).size())

    print("\nNumber of varieties:")
    print(df.groupby("class_name")["variety_name"].nunique())

    print("\nFirst rows:")
    print(df.head())


if __name__ == "__main__":
    main()
