
import matplotlib.pyplot as plt

from config.settings import CLASS_NAMES
from src.fruit_cnn.data.augmentation_dataset import get_training_batch


def visualize_augmentation_comparison(num_images=8):
    """
    Display augmented images from E2 and E3 side by side.
    """

    e2_images, e2_labels = get_training_batch("E2")
    e3_images, e3_labels = get_training_batch("E3")

    fig, axes = plt.subplots(
        num_images,
        2,
        figsize=(8, num_images * 3)
    )

    for i in range(num_images):

        axes[i, 0].imshow(e2_images[i].numpy())
        axes[i, 0].set_title(
            f"E2 - {CLASS_NAMES[int(e2_labels[i].numpy())]}"
        )
        axes[i, 0].axis("off")

        axes[i, 1].imshow(e3_images[i].numpy())
        axes[i, 1].set_title(
            f"E3 - {CLASS_NAMES[int(e3_labels[i].numpy())]}"
        )
        axes[i, 1].axis("off")

    plt.tight_layout()
    plt.show()
