"""Simulated changes of the camera or the scene, applied to the 640 x 640 image, strength 1 to 3."""
import numpy as np
from PIL import Image, ImageFilter


def _bytes(x):
    return np.clip(x * 255 + 0.5, 0, 255).astype(np.uint8)


def dusk(pixels, s, rng):
    gamma, gain = (1.3, 1.7, 2.2)[s], (0.8, 0.6, 0.4)[s]
    return _bytes((pixels / 255) ** gamma * gain * np.array([0.95, 0.97, 1.05]))


def fog(pixels, s, rng):
    a = (0.2, 0.4, 0.6)[s]
    return _bytes(pixels / 255 * (1 - a) + 0.8 * a)


def blur(pixels, s, rng):
    return np.asarray(Image.fromarray(pixels).filter(ImageFilter.GaussianBlur((1, 2, 4)[s])))


def low_resolution(pixels, s, rng):
    side = (320, 200, 128)[s]
    small = Image.fromarray(pixels).resize((side, side), Image.Resampling.BILINEAR)
    return np.asarray(small.resize(pixels.shape[1::-1], Image.Resampling.BILINEAR))


def noise(pixels, s, rng):
    return _bytes((pixels + rng.normal(0, (8, 16, 32)[s], pixels.shape)) / 255)


KINDS = {"dusk": dusk, "fog": fog, "blur": blur, "low_resolution": low_resolution, "noise": noise}


def apply(pixels, kind, strength, seed=0):
    return KINDS[kind](pixels, strength - 1, np.random.default_rng(seed))
