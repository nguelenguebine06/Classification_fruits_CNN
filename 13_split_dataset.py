
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split



# 1. PROJECT CONFIGURATION
PROJECT_DIR = Path(__file__).resolve().parent

INPUT_FILE = PROJECT_DIR / "data" / "dataset_manifest.csv"
OUTPUT_DIR = PROJECT_DIR / "data"

OUTPUT_FILE = OUTPUT_DIR / "dataset_manifest_split.csv"

VALIDATION_SIZE = 0.20
RANDOM_STATE = 42

CLASSES = ["Apple", "Banana", "Cherry"]


# 2. LOAD AND CHECK DATA
def load_manifest():

    if not INPUT_FILE.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "image_path",
        "class_name",
        "variety_name",
        "split"
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df["image_path"].duplicated().any():
        raise ValueError("Duplicate image paths detected.")

    return df


# 3. SPLIT TRAINING DATA
def split_training_data(df):

    training_data = df[df["split"] == "train"].copy()
    test_data = df[df["split"] == "test"].copy()

    # Stratified split based on the main fruit class
    train_data, validation_data = train_test_split(
        training_data,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=training_data["class_name"]
    )

    # Explicitly assign split labels
    train_data = train_data.copy()
    validation_data = validation_data.copy()
    test_data = test_data.copy()

    train_data["split"] = "train"
    validation_data["split"] = "validation"
    test_data["split"] = "test"

    # Combine all partitions
    final_df = pd.concat(
        [train_data, validation_data, test_data],
        ignore_index=True
    )

    final_df = final_df.sort_values(
        by=["split", "class_name", "variety_name", "image_path"]
    ).reset_index(drop=True)

    return final_df


# 4. DISPLAY SPLIT STATISTICS
def display_statistics(df):

    print("\n========== SPLIT DISTRIBUTION ==========")

    print("\nNumber of images per split:")
    print(df["split"].value_counts().sort_index())

    print("\nNumber of images per class and split:")
    print(
        df.groupby(["split", "class_name"])
        .size()
        .unstack(fill_value=0)
    )

    print("\nPercentage per class within each split:")

    for split_name, group in df.groupby("split"):

        percentages = (
            group["class_name"]
            .value_counts(normalize=True)
            .mul(100)
            .round(2)
        )

        print(f"\n{split_name.upper()}:")
        print(percentages)


# 5. MAIN
def main():

    print("Loading dataset manifest...")

    df = load_manifest()

    print(f"Loaded {len(df)} images.")

    final_df = split_training_data(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    final_df.to_csv(OUTPUT_FILE, index=False)

    print("\nDataset split successfully generated.")
    print(f"Output: {OUTPUT_FILE}")

    display_statistics(final_df)

    print("\nTotal images:", len(final_df))


if __name__ == "__main__":
    main()
