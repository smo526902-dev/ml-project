"""Image preprocessing and feature extraction for Part B (Fruits-360).

The notebook and the GUI both import this file, so an uploaded image goes
through exactly the same steps as the training images.
None of these functions learn anything from data: they are fixed rules,
so they cannot leak information from the test set.
"""
import numpy as np
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog

IMG_SIZE = 64            # every image is resized to IMG_SIZE x IMG_SIZE
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(8, 8),
                  cells_per_block=(2, 2), block_norm="L2-Hys")
HIST_BINS = (16, 8, 8)   # bins for Hue, Saturation, Value
BG_S_MAX, BG_V_MIN = 0.10, 0.90   # a pixel with low saturation and high brightness is white background


def load_image(source, size=IMG_SIZE):
    """Open an image (path or file object), force RGB, resize, and scale pixels to [0, 1]."""
    img = Image.open(source).convert("RGB")
    img = img.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def raw_pixels(img):
    """Flatten the normalised image: 64 * 64 * 3 = 12,288 numbers."""
    return img.ravel()


def hog_features(img):
    """Histogram of Oriented Gradients on the grayscale image: describes shape and edges."""
    return hog(rgb2gray(img), **HOG_PARAMS).astype(np.float32)


def fruit_mask(img):
    """True for fruit pixels, False for the white background."""
    hsv = rgb2hsv(img)
    background = (hsv[..., 1] < BG_S_MAX) & (hsv[..., 2] > BG_V_MIN)
    return ~background


def color_histogram(img):
    """HSV colour histogram computed on fruit pixels only, each channel normalised to sum to 1."""
    hsv = rgb2hsv(img)
    mask = fruit_mask(img)
    if mask.sum() < 10:          # almost no fruit found: fall back to the whole image
        mask = np.ones(mask.shape, dtype=bool)
    parts = []
    for channel, bins in zip(range(3), HIST_BINS):
        h, _ = np.histogram(hsv[..., channel][mask], bins=bins, range=(0.0, 1.0))
        parts.append(h / h.sum())
    return np.concatenate(parts).astype(np.float32)


FEATURE_SETS = {
    "raw_pixels": raw_pixels,
    "hog": hog_features,
    "color_hist": color_histogram,
    "hog+color": lambda img: np.concatenate([hog_features(img), color_histogram(img)]),
}


def extract(img, kind="hog+color"):
    """Turn one preprocessed image into a 1-D feature vector."""
    return FEATURE_SETS[kind](img)
