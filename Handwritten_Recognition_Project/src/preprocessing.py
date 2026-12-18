import cv2
import numpy as np

def preprocess_image(image):
    """Convert an uploaded image into a binary image."""
    if image is None:
        raise ValueError("Image is empty")

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11, 2
    )
    return gray, binary


def normalize_character(binary):
    """Resize a character to the MNIST 28x28 input format."""
    points = cv2.findNonZero(binary)

    if points is None:
        raise ValueError("No character detected")

    x, y, w, h = cv2.boundingRect(points)
    crop = binary[y:y+h, x:x+w]

    size = 20
    scale = size / max(w, h)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(crop, (new_w, new_h))

    canvas = np.zeros((28, 28), dtype=np.uint8)

    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    canvas[
        y_offset:y_offset+new_h,
        x_offset:x_offset+new_w
    ] = resized

    return canvas.astype("float32") / 255.0
