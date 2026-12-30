"""Fixed pixel descriptors shared by page images and molecular drawings."""

from functools import lru_cache

import numpy as np
from PIL import Image
from scipy.fft import dctn

from .encoder import generator
from .topology import unit


def patch(image):
    width, height = image.size
    scale = 64 / max(width, height)
    resized = max(1, round(width * scale)), max(1, round(height * scale))
    canvas = Image.new("RGB", (64, 64), "white")
    offset = ((64 - resized[0]) // 2, (64 - resized[1]) // 2)
    canvas.paste(image.resize(resized, Image.Resampling.BILINEAR), offset)
    return np.asarray(canvas, dtype=np.float32) / 255


def gradient_histograms(horizontal, vertical, magnitude):
    count = len(magnitude)
    angle = np.mod(np.arctan2(vertical, horizontal), np.pi) * (9 / np.pi)
    lower = np.floor(angle).astype(int) % 9
    fraction = angle - np.floor(angle)
    histograms = np.zeros((count, 4, 4, 9), dtype=np.float32)
    for index in range(9):
        votes = magnitude * ((lower == index) * (1 - fraction) + ((lower + 1) % 9 == index) * fraction)
        histograms[..., index] = votes.reshape(count, 4, 16, 4, 16).sum((2, 4))
    return unit(histograms.reshape(count, 16, 9)).reshape(count, -1)


def texture_histograms(gray):
    center = gray[:, 1:-1, 1:-1]
    patterns = np.zeros(center.shape, dtype=np.uint8)
    offsets = ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0))
    for bit, (row, column) in enumerate(offsets):
        neighbor = gray[:, row:row + 62, column:column + 62]
        patterns |= (neighbor >= center).astype(np.uint8) << bit
    histograms = np.zeros((len(gray), 2, 2, 16), dtype=np.float32)
    bins = patterns // 16
    for index in range(16):
        histograms[..., index] = (bins == index).reshape(len(gray), 2, 31, 2, 31).mean((2, 4))
    return histograms


def descriptor(rgb):
    count = len(rgb)
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    vertical, horizontal = np.gradient(gray, axis=(1, 2))
    magnitude = np.hypot(horizontal, vertical)
    gradients = gradient_histograms(horizontal, vertical, magnitude)
    texture = texture_histograms(gray)
    means = rgb.reshape(count, 4, 16, 4, 16, 3).mean((2, 4)).reshape(count, -1)
    color = np.c_[means, rgb.std((1, 2))]
    frequency = dctn(gray, type=2, axes=(1, 2), norm="ortho")[:, :8, :8]
    coarse = gray.reshape(count, 8, 8, 8, 8).mean((2, 4))
    ink = (gray < 0.8).reshape(count, 4, 16, 4, 16).mean((2, 4)).reshape(count, -1)
    energy = magnitude.reshape(count, 4, 16, 4, 16).mean((2, 4)).reshape(count, -1)
    blocks = (color, gradients, texture, frequency, coarse, np.c_[ink, energy])
    return np.concatenate([unit(block.reshape(count, -1)) for block in blocks], axis=1)


@lru_cache(maxsize=2)
def projection(key, dimension):
    stream = generator((20261112, key, dimension))
    return stream.normal(0, 1 / np.sqrt(128), (dimension, 128)).astype(np.float32)


def project(images, key):
    features = descriptor(images)
    return unit(features @ projection(key, features.shape[1])).astype(np.float32)


def extract(image_file, boxes):
    """Compute aligned local vectors and one whole-image vector from RGB pixels."""
    with Image.open(image_file) as original:
        image = original.convert("RGB")
    width, height = image.size
    page = project(patch(image)[None], "page")[0]
    local = []
    for start in range(0, len(boxes), 64):
        patches = []
        for box in boxes[start:start + 64]:
            left, top = np.floor(box[:2] * [width, height]).astype(int)
            right, bottom = np.ceil(box[2:] * [width, height]).astype(int)
            left, top = min(max(left, 0), width - 1), min(max(top, 0), height - 1)
            right, bottom = min(max(right, left + 1), width), min(max(bottom, top + 1), height)
            patches.append(patch(image.crop((left, top, right, bottom))))
        local.append(project(np.stack(patches), "local"))
    return np.concatenate(local), page
