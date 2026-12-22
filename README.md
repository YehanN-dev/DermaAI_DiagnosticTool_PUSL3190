# DermaAI

**An explainable skin lesion classifier, built as an academic research prototype and reported with its failures.**

DermaAI takes a dermoscopic image, scores it against seven lesion classes, shows a Grad-CAM heatmap of the regions behind the prediction, and flags results it is unsure about.

> **Not a medical device.** It has not been clinically validated. Do not use it to check a real skin concern; see a doctor.

![Result page](screenshots/final_system_evidence/04_result_page_top.png)

## How good is it?

Results on 1,549 held-out HAM10000 images. No lesion appears in both training and test data.

| Measure | DermaAI | Always guessing "common mole" |
|---|---:|---:|
| Accuracy | 64.2% | **64.6%** |
| Balanced accuracy | **61.8%** | 14.3% |
| Macro F1 | **0.472** | 0.112 |
| Melanoma recall | **43.5%** (80 of 184) | 0% |

Accuracy alone hides the problem: two thirds of the images are common moles, so a model that never looks at the image scores just as well. DermaAI does learn all seven classes, but it **missed 104 of 184 melanomas**. That is why it stays a research prototype. The [model card](MODEL_CARD.md) has the full breakdown.

## Try it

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

Then open http://127.0.0.1:5000. Uploaded images stay on your computer. The app deletes any older than an hour the next time an image is analysed.

**Demo samples** are not in the repository yet. To add them, download HAM10000 and run `python scripts/add_demo_samples.py path/to/dataset_extracted`. It takes the first test image of each class, whether or not the model gets it right.

## How it works

1. **Classify:** a MobileNetV2 network, pretrained on ImageNet and partly fine-tuned on HAM10000, scores seven classes.
2. **Explain:** Grad-CAM highlights the regions that pushed the model towards its answer. A convincing heatmap can still sit behind a wrong answer.
3. **Hold back:** when confidence is very low, the app hides the result instead of guessing. These limits were set by hand and have not been validated.

SHAP was tested in the notebooks as supporting evidence. It was too slow for live use.

## Repository

| Folder | Contents |
|---|---|
| `flask_app/` | Web app, prediction and Grad-CAM code |
| `notebooks/` | Data preparation, training, explainability and calibration, 01 to 05 |
| `outputs/` | Saved metrics, plots and data splits |
| `models/` | Trained models. The app uses `mobilenetv2_finetuned_final_model.keras` |
| `tests/` | App tests: `pip install pytest`, then `python -m pytest` |

`requirements.txt` is the original full Windows environment. `requirements-app.txt` is what the app needs.

## Data and credits

Trained on [HAM10000](https://doi.org/10.1038/sdata.2018.161) (Tschandl, Rosendahl and Kittler, 2018). The dataset has its own non-commercial licence, so check it before reusing the images.

Built by **Yehan Namarathna** as a final year project (PUSL3190), BSc (Hons) Computer Science, University of Plymouth, delivered through NSBM Green University.
