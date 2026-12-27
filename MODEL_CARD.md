# Model card: DermaAI v2.0

| | |
|---|---|
| **Model** | EfficientNetV2-B2, ImageNet pretrained, whole network fine-tuned on HAM10000 |
| **File** | `models/dermaai_m07.keras` |
| **Input** | One dermoscopic image, resized to 224 x 224 |
| **Output** | Scores for seven lesion classes, plus a separate melanoma check |
| **Status** | Independent research prototype, December 2026. Not clinically validated |

The university project used an earlier MobileNetV2 model. Its [model card](docs/MODEL_CARD_v1.md) is kept unchanged.

## Intended use

Learning, research and demonstration of explainable image classification.

**Do not use it** to diagnose, screen, triage or reassure anyone, or on phone photos. It assigns one of its seven classes to any readable image, even one that isn't skin.

## Training

- **Data:** 6,985 training, 1,481 validation and 1,549 test images, the same splits as v1.0. Splits are by lesion, so photos of one lesion never cross them. Patient identities aren't available, so one patient could still appear in more than one split.
- **Method:** 2 epochs on the new output layer, then up to 25 epochs on the whole network, with a loss adjusted for how common each class is. The checkpoint with the best validation macro AUC was kept. Probabilities and the melanoma check were tuned on validation data only.

## Main evidence: repeated cross-validation

8,466 development images in five lesion-grouped folds, repeated with three random seeds. For each seed, every image was scored once by a model that did not train on it. The comparison is a partly fine-tuned MobileNetV2 on the same folds.

| Mean of three seeds | Earlier MobileNetV2 baseline | EfficientNetV2-B2 recipe |
|---|---:|---:|
| Accuracy | 0.676 | 0.819 |
| Macro F1 | 0.480 | 0.675 |
| Melanoma recall, top prediction | 0.485 | 0.552 (0.503 to 0.636 between seeds) |

These folds were also used in earlier experiments, so this is internal evidence, not independent confirmation.

## The released model on the test set

1,549 images. **This test set had already been used in the university project and to rehearse the code for this version**, so treat these numbers as supporting evidence and possibly optimistic.

| Class | Meaning | Test images | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| akiec | Actinic keratosis / intraepithelial carcinoma | 67 | 0.892 | 0.493 | 0.635 |
| bcc | Basal cell carcinoma | 98 | 0.802 | 0.663 | 0.726 |
| bkl | Benign keratosis-like lesion | 163 | 0.649 | 0.748 | 0.695 |
| df | Dermatofibroma | 13 | 0.611 | 0.846 | 0.710 |
| **mel** | **Melanoma** | **184** | **0.658** | **0.533** | **0.589** |
| nv | Common mole | 1,001 | 0.900 | 0.952 | 0.925 |
| vasc | Vascular lesion | 23 | 0.941 | 0.696 | 0.800 |

| Overall | v1.0 | v2.0 (95% interval) |
|---|---:|---:|
| Accuracy | 0.642 | 0.838 (0.814 to 0.862) |
| Balanced accuracy | 0.617 | 0.704 (0.645 to 0.761) |
| Macro F1 | 0.472 | 0.726 (0.662 to 0.777) |
| Melanoma recall, top prediction | 0.435 | 0.533 (0.434 to 0.630) |

## Tested in other clinics

On 25 December 2026 the released model was scored once on two outside datasets. The plan, the cut-off and the limits for "held up" were fixed first, and nothing was changed afterwards. The question was simpler than naming all seven classes: does the model separate cancer or pre-cancer (`mel`, `bcc`, `akiec`) from benign lesions?

| | Internal cross-validation | [HIBA](https://doi.org/10.34970/587329), Argentina | [MILK10k](https://doi.org/10.34970/648456), five centres |
|---|---:|---:|---:|
| Images | 8,466 | 1,159 | 3,801 |
| AUC (95% interval) | 0.915 (0.905 to 0.923) | 0.902 (0.869 to 0.928) | 0.803 (0.786 to 0.820) |
| Cancers and pre-cancers caught | 81% | 72% | 82% |
| False alarms on benign lesions | 16% | 9% | 36% |
| **Reading** | | **Held up** | **Did not hold up** |

"Held up" means that AUC fell by 0.05 or less. "Did not hold up" means that it fell by more than 0.10.

- **HIBA** is a hospital with no lesions in HAM10000. The model ranked lesions almost as well there, but missed more cancers at the same cut-off, so one cut-off does not suit every clinic.
- **MILK10k** mostly holds lesions that were suspicious enough to be removed, which may explain the many false alarms. That was not tested.
- **859 MILK10k lesions were removed first** because they are also in HAM10000. The files used here do not mark them, so both sets were matched by their ISIC Archive lesion identifiers. Other researchers [reported this overlap earlier](https://arxiv.org/html/2607.26765v1).
- The cut-off in this test is not used in the app. The app shows class scores and the melanoma check described below, and that check was not tested on outside data.

## Known problems

- **It still misses melanoma.** The top prediction missed 86 of 184. The gain over v1.0 on this test set is not established: the 95% interval for the change runs from -0.017 to +0.211.
- **It finds fewer actinic keratoses than v1.0.** Recall fell from 0.687 to 0.493 on 67 images, although far fewer of its `akiec` answers are wrong.
- **Rare classes are uncertain.** With 13 dermatofibroma images, one image moves recall by almost 8 points.

## The melanoma check

The app also warns whenever the melanoma score reaches 0.2009, even if another class came top. On the test images it caught 142 of 184 melanomas (0.772), below the 0.85 it was set to reach on validation data. Fewer than half of the images it flagged were melanoma (0.461). **No warning does not mean no melanoma.**

## Fairness and local relevance

HAM10000 was collected in Austria and Australia and has no skin tone labels. In MILK10k, which has its own six-level skin tone label, there is **an early sign that the model misses more cancers on darker skin**: it caught 33 of 48 cancers and pre-cancers in the two darkest levels (69%), against 82% in the three lightest. The difference is 13 points, with a 95% interval from 1 to 27.

This is a warning sign, not proof. The group is small, several comparisons were made, and the mix of diagnoses differs between the groups. It needs a proper study.

None of the data comes from Sri Lanka or elsewhere in South Asia, so nothing here supports a claim about patients there.

## Explanations and safeguards

Grad-CAM shows what influenced a prediction, not whether it is right. The app hides a result when top confidence is below 0.36, or below 0.45 with less than 0.08 between the top two classes. Those limits were chosen by hand and have not been validated. A hidden result still shows the melanoma check.
