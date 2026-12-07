"""Core functions shared by the notebook (Section 4.10) and the Streamlit app.

Every step repeats the notebook exactly: the same crop, pad and resize (Section 2.12),
the same model (EfficientNet-B0 with the baseline head, Section 4.1), the same
referral score and thresholds (Section 4.7) and the same Grad-CAM (Section 4.9).
"""
import json
import os

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

IMG_SIZE = 256
N_CLASSES = 5
SPATIAL_DROPOUT = 0.2
GRADES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
# Referral thresholds chosen on the validation set only (Section 4.7, Table 20).
# The notebook saves them to thresholds.json next to this file; the values below are those of the submitted run.
THRESHOLDS = {"UK standard (specificity at least 95%)": 0.501,
              "FDA endpoint (specificity at least 82.5%)": 0.114}
_saved = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thresholds.json")
if os.path.exists(_saved):
    with open(_saved) as f:
        THRESHOLDS = json.load(f)


def crop_to_retina(img_bgr, thresh=10, min_frac=0.01):
    """Cut away rows and columns with (almost) no retina (Section 2.12)."""
    mask = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) > thresh
    rows = np.where(mask.mean(axis=1) > min_frac)[0]
    cols = np.where(mask.mean(axis=0) > min_frac)[0]
    if len(rows) == 0 or len(cols) == 0:
        raise ValueError("No retina found: the image looks completely dark.")
    return img_bgr[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def pad_to_square(img):
    """Add equal black strips to the short side so nothing is stretched."""
    h, w = img.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    return cv2.copyMakeBorder(img, top, side - h - top, left, side - w - left,
                              cv2.BORDER_CONSTANT, value=0)


def standardise(img_bgr, size=IMG_SIZE):
    """Crop to the retina, pad to square, resize to size x size (BGR in, RGB out)."""
    sq = pad_to_square(crop_to_retina(img_bgr))
    interp = cv2.INTER_AREA if sq.shape[0] >= size else cv2.INTER_CUBIC
    return cv2.cvtColor(cv2.resize(sq, (size, size), interpolation=interp), cv2.COLOR_BGR2RGB)


def build_model():
    """EfficientNet-B0 backbone with the baseline head (Section 4.1). Weights are loaded afterwards."""
    base = keras.applications.EfficientNetB0(include_top=False, weights=None,
                                             input_shape=(IMG_SIZE, IMG_SIZE, 3))
    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = keras.layers.SpatialDropout2D(SPATIAL_DROPOUT)(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    outputs = keras.layers.Dense(N_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="efficientnetb0"), base


def load_model(weights_path):
    """Rebuild the network and load the fine-tuned weights saved in Section 4.2."""
    model, base = build_model()
    model.load_weights(weights_path)
    return model, base


def grad_cam(model, base, rgb_uint8):
    """Grad-CAM (Selvaraju et al., 2017) for the predicted grade, as in Section 4.9.
    Returns the 0-1 heatmap at image size and the five grade probabilities."""
    prep = keras.applications.efficientnet.preprocess_input
    x = tf.convert_to_tensor(prep(rgb_uint8[None].astype("float32")))
    gap = next(l for l in model.layers if isinstance(l, keras.layers.GlobalAveragePooling2D))
    head = model.layers[-1]
    with tf.GradientTape() as tape:
        fmap = base(x, training=False)
        tape.watch(fmap)
        logits = tf.matmul(gap(fmap), head.kernel) + head.bias       # class scores before softmax
        pred = tf.argmax(logits, axis=1)
        score = tf.reduce_sum(tf.gather(logits, pred, axis=1, batch_dims=1))
    weights = tf.reduce_mean(tape.gradient(score, fmap), axis=(1, 2))
    cam = tf.nn.relu(tf.einsum("nhwc,nc->nhw", fmap, weights)).numpy()[0]
    heat = cv2.resize(cam, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    heat = heat / heat.max() if heat.max() > 0 else heat
    return heat, tf.nn.softmax(logits).numpy()[0]


def overlay(rgb_uint8, heat, alpha=0.45):
    """Heatmap on top of the image; the black background is left untouched."""
    colour = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    mixed = (rgb_uint8 * (1 - alpha) + colour * alpha).astype(np.uint8)
    retina = rgb_uint8.max(axis=2) > 10
    return np.where(retina[..., None], mixed, rgb_uint8)


def referral(probs, threshold):
    """Referral score = probability of Moderate, Severe or Proliferative (Section 4.7)."""
    score = float(probs[2:].sum())
    return score, score >= threshold


def analyse(model, base, img_bgr, threshold=0.501):
    """Full pipeline for one photograph: standardise, predict, explain, decide on referral."""
    rgb = standardise(img_bgr)
    heat, probs = grad_cam(model, base, rgb)
    score, refer = referral(probs, threshold)
    return {"image": rgb, "heat": heat, "overlay": overlay(rgb, heat), "probs": probs,
            "grade": int(probs.argmax()), "referral_score": score, "refer": refer}
