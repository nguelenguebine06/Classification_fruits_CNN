
from pathlib import Path
import matplotlib.pyplot as plt

from importlib.util import spec_from_file_location, module_from_spec


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

IMAGE_TEST_DIR = PROJECT_DIR / "image_test"
OUTPUT_DIR = PROJECT_DIR / "graphiques"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "real_images_preprocessed.png"

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# ============================================================
# 2. REUSE EXISTING PREPROCESSING FUNCTION
# ============================================================

PIPELINE_PATH = PROJECT_DIR / "16_build_tf_data_pipeline.py"

spec = spec_from_file_location(
    "data_pipeline",
    PIPELINE_PATH
)

data_pipeline = module_from_spec(spec)
spec.loader.exec_module(data_pipeline)

load_and_preprocess_image = data_pipeline.load_and_preprocess_image


# ============================================================
# 3. LOAD REAL IMAGES
# ============================================================

image_paths = sorted(
    path for path in IMAGE_TEST_DIR.iterdir()
    if path.is_file()
    and path.suffix.lower() in SUPPORTED_EXTENSIONS
)

if not image_paths:
    raise ValueError("No images found in image_test.")


# ============================================================
# 4. PREPROCESS AND VISUALIZE
# ============================================================

n_images = len(image_paths)

fig, axes = plt.subplots(
    1,
    n_images,
    figsize=(4 * n_images, 5)
)

if n_images == 1:
    axes = [axes]

for ax, image_path in zip(axes, image_paths):

    # Reuse existing preprocessing
    image = load_and_preprocess_image(
        str(image_path).encode("utf-8")
    )

    print(f"\nImage: {image_path.name}")
    print("Shape:", image.shape)
    print("Dtype:", image.dtype)
    print("Min pixel:", image.min())
    print("Max pixel:", image.max())

    ax.imshow(image)
    ax.set_title(image_path.name)
    ax.axis("off")


# ============================================================
# 5. SAVE VISUALIZATION
# ============================================================

plt.suptitle(
    "Real Images After Preprocessing (100 × 100)",
    fontsize=14
)

plt.tight_layout()

plt.savefig(
    OUTPUT_FILE,
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print(f"\nVisualization saved to: {OUTPUT_FILE}")
