# Five-grade diabetic retinopathy classification on APTOS 2019

CM4126 Computer Vision coursework, Robert Gordon University. Solomon Odubanjo (2612120), December 2026.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sojourner-so/CM4126-diabetic-retinopathy/blob/main/Solomon_Odubanjo_2612120_CM4126.ipynb)

This repository holds the notebook, a Streamlit app and everything needed to reproduce the results. A convolutional neural network grades a colour retinal photograph into the five levels of the international diabetic retinopathy (DR) scale: No DR, Mild, Moderate, Severe and Proliferative.

## Results (test set, 523 images)

| Model | Test QWK | Accuracy (%) | Macro-F1 | Referable DR sensitivity (%) | Referable DR specificity (%) | Parameters (millions) |
|---|---|---|---|---|---|---|
| Baseline CNN, trained from scratch | 0.648 | 61.2 | 0.399 | 71.4 | 89.1 | 0.98 |
| **EfficientNet-B0, fine-tuned (final model)** | **0.906** | **81.6** | **0.680** | **85.7** | **97.8** | 4.06 |
| ResNet-50, top stage fine-tuned (final ResNet-50) | 0.859 | see notebook | 0.599 | 81.3 | 95.0 | 23.60 |
| GREEN + EfficientNet-B0 (Liu et al., 2020, reported) | 0.910 | 84.8 (weighted) | not used | not used | not used | not used |

QWK is quadratic weighted kappa. With referral thresholds tuned on the validation set, the final model reaches 87.2% sensitivity at 97.8% specificity (UK standard) or 99.0% sensitivity at 87.5% specificity (FDA endpoint). Grad-CAM shows that only 6.1% of the model's attention falls on the black background, which covers 25.7% of each image. The notebook explains every number and the limits of the comparison with GREEN.

## Repository layout

| Path | Contents |
|---|---|
| `Solomon_Odubanjo_2612120_CM4126.ipynb` | The coursework notebook, with all outputs |
| `app/dr_core.py` | The preprocessing, model, referral and Grad-CAM functions shared by the notebook and the app |
| `app/app.py` | The Streamlit app |
| `models/` | Place for the fine-tuned weights (see below) |
| `requirements.txt` | Packages for the app |

## Reproducing the notebook

1. Open the notebook in Google Colab (badge above) with a GPU runtime. On an empty Google Drive every model is trained from scratch, which takes several hours; if Colab disconnects, running the notebook again resumes each run from its last saved epoch.
2. Accept the APTOS 2019 competition rules on Kaggle once. Add your Kaggle API token to Colab Secrets as `KAGGLE_API_TOKEN` (or a legacy key as `KAGGLE_USERNAME` and `KAGGLE_KEY`); if it is missing, the first code cell asks for it with hidden input. Never paste the key into the notebook. If you already have the data, put `train.csv` and the `train_images/` folder in `/content/aptos/` and the download is skipped.
3. Run all cells. The notebook mounts Google Drive and keeps every intermediate file in `MyDrive/CM4126/`: the data provenance record, the split (`split.csv`), the standardised images, the training logs, the weights and the predictions of every run. If a run's log and weights already exist, training is skipped and the saved results are reloaded, so a second run gives the same numbers.
4. The random seed is 42, and the library versions are saved to `MyDrive/CM4126/environment.json` and `requirements_colab.txt`.

The dataset is not included in this repository, because the APTOS 2019 data are covered by the Kaggle competition rules. Download it from https://www.kaggle.com/competitions/aptos2019-blindness-detection/data.

## Running the app

1. Copy the fine-tuned weights from `MyDrive/CM4126/runs/efficientnetb0_ft/best.weights.h5` to `models/efficientnetb0_ft.weights.h5`.
2. Install the packages and start the app:

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

3. Upload a retinal photograph (PNG or JPG). When the app is started from the notebook, it also offers five example test photographs (one per grade) in a drop-down list; these are copied from the APTOS data on your own Drive and are not in this repository, because the Kaggle competition rules do not allow sharing the dataset. The app standardises it, shows the predicted grade and the probability of each grade, makes the referral decision under the UK or FDA threshold, and draws the Grad-CAM heatmap.

The app can also be started from Colab: set `RUN_APP = True` in Section 4.10 of the notebook. It can be deployed on Streamlit Community Cloud by pointing it to `app/app.py` in this repository.

The app is a research and teaching demonstration. It is not a medical device and must not be used for clinical decisions.

## Use of generative AI

Claude (Anthropic) was used as an AI coding and writing assistant, as allowed by the coursework brief (categories 2, 3 and 4). The full acknowledgement is at the end of the notebook.

## References

Karthik, Maggie and Dane, S. (2019) *APTOS 2019 Blindness Detection*. Kaggle. Available at: https://www.kaggle.com/competitions/aptos2019-blindness-detection (Accessed: 14 November 2026).

Liu, S., Gong, L., Ma, K. and Zheng, Y. (2020) 'GREEN: a graph residual re-ranking network for grading diabetic retinopathy', in *Medical Image Computing and Computer Assisted Intervention - MICCAI 2020*. Lecture Notes in Computer Science, 12265. Cham: Springer, pp. 585-594. Available at: https://doi.org/10.1007/978-3-030-59722-1_56.

The full reference list is in Section 6 of the notebook.
