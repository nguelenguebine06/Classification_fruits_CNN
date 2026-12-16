
from pathlib import Path
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
MANIFEST_FILE = PROJECT_DIR / "data" / "dataset_manifest.csv"

REQUIRED_COLUMNS = {
    "image_path",
    "class_name",
    "variety_name",
    "split"
}

EXPECTED_CLASSES = {"Apple", "Banana", "Cherry"}
EXPECTED_SPLITS = {"train", "test"}

EXPECTED_VARIETIES = {
    "Apple": 30,
    "Banana": 6,
    "Cherry": 16
}


# 2. VALIDATION FUNCTIONS
def validate_manifest(df):

    errors = []

    # Check required columns
    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        errors.append(
            f"Missing columns: {sorted(missing_columns)}"
        )

    if errors:
        return errors

    # Check missing values
    missing_values = df[list(REQUIRED_COLUMNS)].isnull().sum()

    for column, count in missing_values.items():
        if count > 0:
            errors.append(
                f"{column}: {count} missing values"
            )

    # Check image paths
    paths = df["image_path"].dropna().map(Path)
    missing_paths = paths[~paths.map(lambda path: path.is_file())]

    if not missing_paths.empty:
        errors.append(
            f"{len(missing_paths)} image paths do not exist"
        )

    # Check duplicate paths
    duplicate_count = df["image_path"].duplicated().sum()

    if duplicate_count > 0:
        errors.append(
            f"{duplicate_count} duplicate image paths"
        )

    # Check classes
    actual_classes = set(df["class_name"].dropna().unique())

    if actual_classes != EXPECTED_CLASSES:
        errors.append(
            f"Unexpected classes: {actual_classes}"
        )

    # Check splits
    actual_splits = set(df["split"].dropna().unique())

    if actual_splits != EXPECTED_SPLITS:
        errors.append(
            f"Unexpected splits: {actual_splits}"
        )

    # Check variety counts
    actual_varieties = (
        df.groupby("class_name")["variety_name"]
        .nunique()
        .to_dict()
    )

    for class_name, expected_count in EXPECTED_VARIETIES.items():

        actual_count = actual_varieties.get(class_name, 0)

        if actual_count != expected_count:
            errors.append(
                f"{class_name}: expected {expected_count} varieties, "
                f"found {actual_count}"
            )

    return errors


# 3. MAIN
def main():

    if not MANIFEST_FILE.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_FILE}"
        )

    print("Loading dataset manifest...")

    df = pd.read_csv(MANIFEST_FILE)

    print(f"Loaded {len(df)} records.")

    errors = validate_manifest(df)

    print("\n========== VALIDATION REPORT ==========")

    if errors:
        print("VALIDATION FAILED")

        for error in errors:
            print(f"[ERROR] {error}")

        raise SystemExit(1)

    print("[OK] Required columns")
    print("[OK] Missing values")
    print("[OK] Image paths")
    print("[OK] Duplicate paths")
    print("[OK] Classes")
    print("[OK] Train/Test splits")
    print("[OK] Number of varieties")

    print("\nVALIDATION SUCCESSFUL")
    print("The dataset manifest is valid.")


if __name__ == "__main__":
    main()
