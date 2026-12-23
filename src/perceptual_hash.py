"""Compute the 64-bit perceptual hash and its low-frequency reconstruction."""

import imagehash
import numpy as np
from PIL import Image
from scipy.fftpack import dctn, idctn


def phash(img):
    return imagehash.phash(img, hash_size=8, highfreq_factor=4)


def decompose(img):
    grey = img.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(grey, dtype=float)
    block = dctn(pixels)[:8, :8]
    centered = block - np.median(block)
    if not np.array_equal(centered > 0, phash(img).hash):
        raise ValueError("The DCT bits differ from ImageHash")
    coefficients = dctn(pixels, norm="ortho")
    coefficients[8:, :] = 0
    coefficients[:, 8:] = 0
    return grey, centered, idctn(coefficients, norm="ortho")
