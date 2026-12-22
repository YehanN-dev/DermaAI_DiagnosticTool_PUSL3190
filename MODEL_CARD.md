# Model card: DermaAI v1.0

| | |
|---|---|
| **Model** | MobileNetV2, ImageNet pretrained, fine-tuned on HAM10000 |
| **File** | `models/mobilenetv2_finetuned_final_model.keras` |
| **Input** | One dermoscopic image, resized to 224 x 224 |
| **Output** | Scores for seven lesion classes |
| **Status** | Academic prototype, May 2026. Not clinically validated |

## Intended use

Learning, research and demonstration of explainable image classification.

**Do not use it** to diagnose, screen, triage or reassure anyone, or on phone photos. It assigns one of its seven classes to any readable image, even one that isn't skin.

## Training

- **Data:** 6,985 training, 1,481 validation and 1,549 test images. Splits are by lesion, so photos of one lesion never cross them. Patient identities aren't available, so one patient could still appear in more than one split.
- **Method:** 8 epochs with the backbone frozen, then 3 epochs on the last 30 layers, with class weights. The checkpoint with the best validation accuracy was kept.

## Results by class

| Class | Meaning | Test images | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| akiec | Actinic keratosis / intraepithelial carcinoma | 67 | 0.374 | 0.687 | 0.484 |
| bcc | Basal cell carcinoma | 98 | 0.573 | 0.520 | 0.545 |
| bkl | Benign keratosis-like lesion | 163 | 0.340 | 0.417 | 0.375 |
| df | Dermatofibroma | 13 | 0.082 | 0.846 | 0.150 |
| **mel** | **Melanoma** | **184** | **0.402** | **0.435** | **0.418** |
| nv | Common mole | 1,001 | 0.945 | 0.722 | 0.819 |
| vasc | Vascular lesion | 23 | 0.410 | 0.696 | 0.516 |

Overall: accuracy 0.642, balanced accuracy 0.618, macro F1 0.472, expected calibration error 0.082.

## Known problems

- **It misses melanoma.** Of 184, 104 were labelled as something else, including 29 as a common mole.
- **The last training step made that worse.** Accuracy rose from 0.617 to 0.642 while melanoma recall fell from 0.663 to 0.435. Choosing the checkpoint by accuracy hid the cost.
- **Rare classes are uncertain.** With 13 dermatofibroma images, one image moves recall by almost 8 points.
- **The test set was looked at more than once** during development, so these numbers may be slightly optimistic.

## Fairness and local relevance

HAM10000 was collected in Austria and Australia and has no skin tone labels. Performance on darker skin has **not been measured**. Nothing here supports a claim about patients in Sri Lanka or South Asia.

## Explanations and safeguards

Grad-CAM shows what influenced a prediction, not whether it is right. The app hides a result when top confidence is below 0.36, or below 0.45 with less than 0.08 between the top two classes. Those limits were chosen by hand and have not been validated.
