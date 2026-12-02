"""Shared resize for the FID / FVD / JEDi preprocessing (real stats AND generated videos).

Center-crop to a square, then PIL bicubic resize with antialiasing, done per channel in
float ("clean" resize of clean-fid, Parmar et al. CVPR 2022). The networks themselves were
trained/evaluated with bilinear resizes without antialiasing (TF FID / pytorch-fid:
bilinear 299; FVD: tf.image.resize_bilinear 224; V-JEPA eval: cv2 INTER_LINEAR short side
256 + crop 224), but at small downscale factors. Our inputs are downscaled 2.3x (1.3B),
~3x (real) and 3.4x (5B): without antialiasing each source aliases differently, which
biases the distance. Bicubic + antialiasing is the standard choice for that case.

Kept free of heavy imports so precompute_jedi_stats / evaluate.py workers can use it.
"""

import numpy as np
from PIL import Image


def center_crop_square(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    return frame[top : top + s, left : left + s]


def clean_resize(frame: np.ndarray, size: int) -> np.ndarray:
    """HWC RGB uint8 -> center square crop -> size x size float32 in [0, 255].

    Each channel goes through PIL in mode "F" (float), so there is no uint8 rounding
    between the crop and the network input.
    """
    frame = center_crop_square(frame)
    out = np.empty((size, size, frame.shape[2]), dtype=np.float32)
    for c in range(frame.shape[2]):
        img = Image.fromarray(frame[..., c].astype(np.float32), mode="F")
        out[..., c] = np.asarray(img.resize((size, size), resample=Image.BICUBIC))
    return np.clip(out, 0.0, 255.0)


def clean_resize_uint8(frame: np.ndarray, size: int) -> np.ndarray:
    """Same as clean_resize, rounded to uint8 (for loaders that stack uint8 clips)."""
    return np.round(clean_resize(frame, size)).astype(np.uint8)
