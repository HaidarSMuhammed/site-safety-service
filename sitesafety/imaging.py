"""Image preparation, identical to training: EXIF rotation, RGB, bilinear resize to 640 x 640, values in 0..1."""
import numpy as np
from PIL import Image, ImageOps

SIZE = 640


def square(image):
    """PIL image -> (640 x 640 x 3 uint8, (height, width) of the upright original)."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    size = (image.height, image.width)
    return np.asarray(image.resize((SIZE, SIZE), Image.Resampling.BILINEAR)), size


def tensor(pixels):
    return (pixels.astype(np.float32) / 255).transpose(2, 0, 1)[None].copy()
