
# Baseline experiment
BASELINE_CONFIG = {
    "epochs": 30,
    "patience": 5,
    "learning_rate": 0.001,
}

# HSV experiment
HSV_CONFIG = {
    "epochs": 30,
    "patience": 5,
    "learning_rate": 0.001,
}

# Data augmentation experiments
AUGMENTATION_CONFIG = {
    "epochs": 10,
    "patience": 3,
    "learning_rate": 0.001,
    "rotation": 0.05,
    "translation": 0.05,
    "zoom": 0.10,
    "horizontal_flip": True,
    "brightness": 0.20,
    "contrast": 0.20,
    "background_replacement": True,
}
