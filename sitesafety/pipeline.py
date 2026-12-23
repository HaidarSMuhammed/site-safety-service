"""Bytes of one uploaded image -> workers with verdicts. Nothing is written to disk."""
import io

from PIL import Image

from .compliance import workers
from .data import NAMES
from .imaging import square
from .signals import signals

FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
MAX_BYTES, MAX_PIXELS = 10 * 1024 * 1024, 40_000_000


class BadInput(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def read_image(data, max_pixels=MAX_PIXELS):
    """Check the real format and the size from the header before decoding any pixels."""
    if not data:
        raise BadInput(400, "empty body: send the image file as the request body")
    try:
        image = Image.open(io.BytesIO(data), formats=list(FORMATS.values()))
        if image.width * image.height > max_pixels:
            raise BadInput(413, f"image has more than {max_pixels} pixels")
        image.load()
    except Image.DecompressionBombError as e:
        raise BadInput(413, "image has too many pixels") from e
    except Image.UnidentifiedImageError as e:
        raise BadInput(415, "not a JPEG, PNG or WebP image") from e
    except (OSError, ValueError, SyntaxError) as e:
        raise BadInput(400, "the image is damaged or incomplete") from e
    return image


def check(detector, image, threshold):
    """(response body, label-free signals)."""
    pixels, (height, width) = square(image)
    found = detector(pixels, (height, width), threshold)
    people = workers(found["boxes"], found["scores"], [NAMES[i] for i in found["labels"]])
    body = {"width": width, "height": height, "workers": [
        {"box": [round(float(v), 1) for v in w.box], "score": round(w.score, 4), "verdict": w.state, **w.gear}
        for w in people]}
    return body, signals(pixels, found["scores"])
