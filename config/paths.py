from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = PROJECT_ROOT / "fruits-360_100x100"

FRUITS_DATA_DIR = RAW_DATA_DIR / "fruits-360"

TRAINING_DIR = FRUITS_DATA_DIR / "Training"
TEST_DIR = FRUITS_DATA_DIR / "Test"

MANIFEST_DIR = DATA_DIR

# Models
MODEL_DIR = PROJECT_ROOT / "models"

# Model files
BASELINE_MODEL_PATH = MODEL_DIR / "baseline_best.keras"
HSV_MODEL_PATH = MODEL_DIR / "hsv_best.keras"

# Training histories
BASELINE_HISTORY_PATH = MODEL_DIR / "baseline_training_history.csv"
HSV_HISTORY_PATH = MODEL_DIR / "hsv_training_history.csv"

# Results
RESULTS_DIR = PROJECT_ROOT / "results"
GRAPHS_DIR = PROJECT_ROOT / "graphiques"

# External images
REAL_IMAGES_DIR = PROJECT_ROOT / "image_test"
GENERATED_IMAGES_DIR = PROJECT_ROOT / "image_test_generated"

# Dataset manifests
DATASET_MANIFEST = MANIFEST_DIR / "dataset_manifest.csv"
SPLIT_MANIFEST = MANIFEST_DIR / "dataset_manifest_split.csv"
HSV_MANIFEST = MANIFEST_DIR / "dataset_manifest_hsv.csv"

# Create output directories when needed
OUTPUT_DIRS = [
    MODEL_DIR,
    RESULTS_DIR,
    GRAPHS_DIR,
]