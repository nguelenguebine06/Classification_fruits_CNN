
from pathlib import Path
import matplotlib.pyplot as plt

# Dataset
DATASET_DIR = Path(
    "fruits-360_100x100/fruits-360"
)

PROJECT_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = PROJECT_DIR / "graphiques"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["Apple", "Banana", "Cherry"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}

def count_class_images(split_dir, class_name):

    folders = [
        folder for folder in split_dir.iterdir()
        if folder.is_dir()
        and folder.name.lower().startswith(
            class_name.lower()
        )
    ]

    return sum(
        1
        for folder in folders
        for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in EXTENSIONS
    )

# Récupération des effectifs
splits = ["Training", "Test"]

counts = {}

for split in splits:

    split_dir = DATASET_DIR / split

    counts[split] = []

    for class_name in CLASSES:
        total = count_class_images(
            split_dir, class_name
        )
        counts[split].append(total)

# Affichage des effectifs et pourcentages
for split in splits:

    total = sum(counts[split])

    print(f"\n{split} :")

    for class_name, count in zip(
        CLASSES, counts[split]
    ):
        percentage = count / total * 100

        print(
            f"{class_name}: {count} images "
            f"({percentage:.2f} %)"
        )

# Création du diagramme en barres
x = range(len(CLASSES))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))

bars_train = ax.bar(
    [i - width / 2 for i in x],
    counts["Training"],
    width,
    label="Training"
)

bars_test = ax.bar(
    [i + width / 2 for i in x],
    counts["Test"],
    width,
    label="Test"
)

# Valeurs au-dessus des barres
ax.bar_label(bars_train, padding=3)
ax.bar_label(bars_test, padding=3)

ax.set_title("Distribution des classes - Fruits-360")
ax.set_xlabel("Classes")
ax.set_ylabel("Nombre d'images")

ax.set_xticks(list(x))
ax.set_xticklabels(CLASSES)

ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

# Enregistrement du graphique
output_path = OUTPUT_DIR / "class_distribution.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print(f"\nGraphique enregistré : {output_path}")

plt.show()