import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

MODELS = {
    "m07": {
        "file": "dermaai_m07.keras",
        "name": "EfficientNetV2-B2",
        "version": "v2.0",
        "summary": (
            "EfficientNetV2-B2, with the whole network trained on the HAM10000 dataset. "
            "Accuracy on the 1,549 test images: 83.8 percent, against 64.6 percent for always predicting a common mole. "
            "Its top prediction found 53.3 percent of melanomas, so it still missed almost half of them."
        ),
        # Set on validation data. On the test images this check caught 142 of 184 melanomas.
        "melanoma_threshold": 0.2009,
    },
    "original": {
        "file": "mobilenetv2_finetuned_final_model.keras",
        "name": "MobileNetV2",
        "version": "v1.0",
        "summary": (
            "MobileNetV2, partly trained on the HAM10000 dataset for the university project. "
            "Final test accuracy: 64.23 percent, about the same as always predicting a common mole. "
            "Melanoma recall: 43.5 percent, so it missed more than half of the melanomas in testing."
        ),
        "melanoma_threshold": None,
    },
}

# DERMAAI_MODEL=original runs the model from the university report.
MODEL_INFO = MODELS[os.environ.get("DERMAAI_MODEL", "m07")]
MODEL_PATH = BASE_DIR / "models" / MODEL_INFO["file"]

UPLOAD_FOLDER = Path(__file__).resolve().parent / "static" / "uploads"
OUTPUT_FOLDER = Path(__file__).resolve().parent / "static" / "outputs"

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

MAX_CONTENT_LENGTH = 8 * 1024 * 1024

LOW_CONFIDENCE_THRESHOLD = 0.45
VERY_LOW_CONFIDENCE_THRESHOLD = 0.36
LOW_MARGIN_THRESHOLD = 0.08