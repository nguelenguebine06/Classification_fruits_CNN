
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

# CONFIGURATION
PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_DIR / "models" / "baseline_best.keras"

OUTPUT_DIR = PROJECT_DIR / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GRAPH_DIR = PROJECT_DIR / "graphiques"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["Apple", "Banana", "Cherry"]
CLASS_LABELS = [0, 1, 2]


# IMPORT DU PIPELINE DE DONNEES
def load_data_pipeline():

    script_path = PROJECT_DIR / "16_build_tf_data_pipeline.py"

    spec = spec_from_file_location("data_pipeline", script_path)

    if spec is None or spec.loader is None:
        raise ImportError("Unable to load data pipeline.")

    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


# CHARGEMENT DU DATASET TEST
def load_test_dataset():

    pipeline = load_data_pipeline()

    manifests = pipeline.load_manifests()

    test_df = manifests["test"]

    test_dataset = pipeline.create_dataset(
        test_df,
        "test"
    )

    print("\n========== TEST DATASET ==========")
    print("Number of test images:", len(test_df))
    print("Number of classes:", len(CLASS_NAMES))
    print("Class distribution:")
    print(test_df["class_name"].value_counts())

    return test_dataset


# CHARGEMENT DU MODELE
def load_trained_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    print("\n========== MODEL LOADED ==========")
    print("Model:", MODEL_PATH.name)
    print("Parameters:", model.count_params())

    return model


# PREDICTIONS
def predict_test_dataset(model, test_dataset):

    y_true = np.concatenate([
        labels.numpy()
        for _, labels in test_dataset
    ])

    probabilities = model.predict(
        test_dataset,
        verbose=1
    )

    y_pred = np.argmax(probabilities, axis=1)

    return y_true, y_pred


# CALCUL DES METRIQUES
def calculate_metrics(y_true, y_pred):

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
        zero_division=0
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    print("\n========== TEST RESULTS ==========")
    print(f"Accuracy: {accuracy:.6f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=CLASS_LABELS,
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    return accuracy, report


# SAUVEGARDE DES METRIQUES
def save_metrics(accuracy, report):

    report_df = pd.DataFrame(report).transpose()

    report_path = OUTPUT_DIR / "baseline_test_classification_report.csv"

    report_df.to_csv(report_path)

    metrics_path = OUTPUT_DIR / "baseline_test_metrics.txt"

    with open(metrics_path, "w", encoding="utf-8") as file:

        file.write("BASELINE CNN - TEST EVALUATION\n")
        file.write("==============================\n\n")
        file.write(f"Accuracy: {accuracy:.6f}\n\n")

        file.write(
            pd.DataFrame(report).transpose().to_string()
        )

    print("\nMetrics saved:")
    print(report_path)
    print(metrics_path)

# MATRICE DE CONFUSION
def save_confusion_matrix(y_true, y_pred):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASS_LABELS
    )

    print("\n========== CONFUSION MATRIX ==========")
    print(cm)

    cm_df = pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    cm_csv_path = OUTPUT_DIR / "baseline_test_confusion_matrix.csv"
    cm_df.to_csv(cm_csv_path)

    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(cm, cmap="Greys")

    ax.set_title("Baseline CNN - Test Confusion Matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")

    ax.set_xticks(CLASS_LABELS)
    ax.set_yticks(CLASS_LABELS)

    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)

    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="black"
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()

    graph_path = GRAPH_DIR / "baseline_test_confusion_matrix.png"

    fig.savefig(graph_path, dpi=300)
    plt.close(fig)

    print("\nConfusion matrix saved:")
    print(cm_csv_path)
    print(graph_path)

def main():

    print("========== LOADING TEST DATASET ==========")

    test_dataset = load_test_dataset()

    print("\n========== LOADING TRAINED MODEL ==========")

    model = load_trained_model()

    print("\n========== GENERATING PREDICTIONS ==========")

    y_true, y_pred = predict_test_dataset(
        model,
        test_dataset
    )

    accuracy, report = calculate_metrics(
        y_true,
        y_pred
    )

    save_metrics(accuracy, report)

    save_confusion_matrix(
        y_true,
        y_pred
    )

    print("\n========== EVALUATION COMPLETED ==========")


if __name__ == "__main__":
    main()
