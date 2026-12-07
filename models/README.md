# Model weights

`efficientnetb0_ft.weights.h5` holds the fine-tuned EfficientNet-B0 weights from the notebook (Section 4.2), copied from `MyDrive/CM4126/runs/efficientnetb0_ft/best.weights.h5` on Google Drive. The app (`app/app.py`) loads them from this folder.

The file is about 33 MB because it also stores the optimiser state saved during training. The app uses only the model weights.
