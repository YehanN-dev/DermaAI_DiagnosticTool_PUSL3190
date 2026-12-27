# DermaAI

**An explainable skin lesion classifier, built as an academic research prototype and reported with its failures.**

DermaAI takes a dermoscopic image, scores it against seven lesion classes, shows a Grad-CAM heatmap of the regions behind the prediction, and flags results it is unsure about.

> **Not a medical device.** It has not been clinically validated. Do not use it to check a real skin concern; see a doctor.

![Result page](screenshots/v2_result_page.png)

## How good is it?

Version 2.0 (December 2026) uses a new model, EfficientNetV2-B2, trained across the whole network. Results on 1,549 HAM10000 test images, with no lesion in both training and test data:

| Measure | v2.0 | v1.0, university project | Always guessing "common mole" |
|---|---:|---:|---:|
| Accuracy | **83.8%** | 64.2% | 64.6% |
| Balanced accuracy | **70.4%** | 61.7% | 14.3% |
| Macro F1 | **0.726** | 0.472 | 0.112 |
| Melanoma recall | **53.3%** (98 of 184) | 43.5% (80 of 184) | 0% |

**Read these with care.** The test set had been used before, so it is supporting evidence. The main evidence is cross-validation on 8,466 images with three random seeds, where the new recipe reached a mean macro F1 of 0.675 against 0.480 for a MobileNetV2 baseline.

**In other clinics, the results were mixed.** The model was scored once on two outside datasets, on the simpler question of cancer or pre-cancer against benign, with the rules fixed in advance:

| | Internal | HIBA, Argentina | MILK10k, five centres |
|---|---:|---:|---:|
| AUC | 0.915 | 0.902 | 0.803 |
| Reading | | Held up | **Did not hold up** |

There is also an early sign that it misses more cancers on darker skin. The groups are too small to be sure.

The top prediction still **missed 86 of 184 melanomas**, and v2.0 finds fewer actinic keratoses than v1.0. A separate melanoma check caught 142 of the 184, but more than half of the images it flags are not melanoma. That is why DermaAI stays a research prototype. The [model card](MODEL_CARD.md) has the full breakdown.

## Try it

**In your browser:** [yehann-dev.github.io/DermaAI_DiagnosticTool_PUSL3190](https://yehann-dev.github.io/DermaAI_DiagnosticTool_PUSL3190/). The model runs on your own device, on seven preset images. Nothing is uploaded.

**Docker** runs the public demo, with preset sample images and uploads turned off:

```bash
docker build -t dermaai .
docker run -p 8000:8000 dermaai
```

Then open http://localhost:8000.

**Python 3.11** runs the original app, with uploads:

```bash
pip install -r requirements-app.txt
cd flask_app
python app.py
```

To run the original university model instead, set `DERMAAI_MODEL=original` first.

Then open http://127.0.0.1:5000. Uploaded images stay on your computer. The app deletes any older than an hour the next time an image is analysed.

**Demo samples** are seven HAM10000 images: the first test image of each class, whether or not the model gets it right. The Docker build downloads them from the ISIC Archive. For the Python version, run `python scripts/fetch_demo_samples.py flask_app/static/samples` and set `DERMAAI_DEMO_MODE=1`.

## How it works

1. **Classify:** an EfficientNetV2-B2 network, pretrained on ImageNet and fine-tuned on HAM10000, scores seven classes.
2. **Explain:** Grad-CAM highlights the regions that pushed the model towards its answer. A convincing heatmap can still sit behind a wrong answer.
3. **Check for melanoma:** a separate, more cautious check warns when the melanoma score is high enough to matter, even if another class came top.
4. **Hold back:** when confidence is very low, the app hides the result instead of guessing. These limits were set by hand and have not been validated.

SHAP was tested in the notebooks on the v1.0 model as supporting evidence. It was too slow for live use.

## Repository

| Folder | Contents |
|---|---|
| `flask_app/` | Web app, prediction and Grad-CAM code |
| `notebooks/` | The university project: data preparation, training, explainability and calibration, 01 to 05 |
| `outputs/` | Saved metrics, plots and data splits |
| `models/` | Trained models. The app uses `dermaai_m07.keras`. The MobileNetV2 files are from the university project |
| `web_demo/` | The browser demo. `scripts/export_web_model.py` converts the model, and a test checks that both versions agree |
| `tests/` | App tests: `pip install pytest`, then `python -m pytest` |

`requirements.txt` is the original full Windows environment. `requirements-app.txt` is what the app needs.

## Data and credits

Trained on [HAM10000](https://doi.org/10.1038/sdata.2018.161) (Tschandl, Rosendahl and Kittler, 2018). The dataset has its own non-commercial licence, so check it before reusing the images.

Built by **Yehan Namarathna** as a final year project (PUSL3190), BSc (Hons) Computer Science, University of Plymouth, delivered through NSBM Green University.
