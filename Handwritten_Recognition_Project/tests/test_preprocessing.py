import numpy as np
from src.preprocessing import preprocess_image, normalize_character
from src.segmentation import segment_characters

def test_preprocessing():
    image = np.full((100, 100), 255, dtype=np.uint8)
    image[20:70, 40:60] = 0

    gray, binary = preprocess_image(image)

    assert gray.shape == image.shape
    assert binary.shape == image.shape

def test_normalization():
    image = np.zeros((40, 40), dtype=np.uint8)
    image[5:35, 10:30] = 255

    result = normalize_character(image)

    assert result.shape == (28, 28)
    assert result.max() <= 1.0

def test_segmentation():
    image = np.zeros((60, 100), dtype=np.uint8)
    image[10:45, 10:25] = 255
    image[10:45, 45:60] = 255

    characters, boxes = segment_characters(image)

    assert len(characters) == 2
    assert len(boxes) == 2
    assert boxes[0][0] < boxes[1][0]
