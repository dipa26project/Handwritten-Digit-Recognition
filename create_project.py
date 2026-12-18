
from pathlib import Path
import zipfile

ROOT = Path("Handwritten_Recognition_Project")

FILES = {
    "requirements.txt": """
tensorflow>=2.16,<2.20
opencv-python
streamlit
opencv-python-headless
numpy
scikit-learn
joblib
Pillow




""",

    ".gitignore": """
venv/
.venv/
__pycache__/
.pytest_cache/
*.pyc
.DS_Store
.streamlit/secrets.toml
models/*.keras
models/*.h5
""",

    "src/__init__.py": "",

    "src/preprocessing.py": '''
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
''',

    "src/segmentation.py": '''
import cv2

def segment_characters(binary):
    """Find separate character regions from left to right."""
    contours, _ = cv2.findContours(
        binary.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        if w >= 4 and h >= 8:
            boxes.append((x, y, w, h))

    boxes.sort(key=lambda item: item[0])

    characters = [
        binary[y:y+h, x:x+w]
        for x, y, w, h in boxes
    ]

    return characters, boxes
''',

    "src/model.py": '''
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models

MODEL_PATH = Path("models/mnist_cnn.keras")

def build_model():
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def train_model(epochs=5):
    (x_train, y_train), (x_test, y_test) = (
        tf.keras.datasets.mnist.load_data()
    )

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = x_train[..., None]
    x_test = x_test[..., None]

    model = build_model()

    model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=128,
        validation_split=0.1
    )

    loss, accuracy = model.evaluate(x_test, y_test)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)

    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Model saved to: {MODEL_PATH}")

    return model
''',

    "src/recognition.py": '''
from pathlib import Path
import numpy as np
from src.preprocessing import normalize_character

MODEL_PATH = Path("models/mnist_cnn.keras")

def load_model():
    import tensorflow as tf

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run: python train_model.py"
        )

    return tf.keras.models.load_model(MODEL_PATH)


def predict_character(model, character_image):
    normalized = normalize_character(character_image)
    batch = normalized.reshape(1, 28, 28, 1)

    probabilities = model.predict(batch, verbose=0)[0]

    digit = int(np.argmax(probabilities))
    confidence = float(np.max(probabilities))

    return digit, confidence
''',

    "train_model.py": '''
from src.model import train_model

if __name__ == "__main__":
    print("Starting MNIST model training...")
    train_model(epochs=5)
    print("Training completed!")
''',

    "app.py": '''
import streamlit as st
import cv2
import numpy as np
from PIL import Image

from src.preprocessing import preprocess_image
from src.segmentation import segment_characters
from src.recognition import load_model, predict_character

st.set_page_config(
    page_title="Handwritten Recognition",
    page_icon="✍️",
    layout="wide"
)

st.title("Handwritten Digit Recognition System")
st.write(
    "Upload a handwritten digit or a line of separated digits "
    "to recognize the content using a CNN model."
)

@st.cache_resource
def get_model():
    return load_model()

try:
    model = get_model()
    st.success("Recognition model loaded successfully.")
except Exception as error:
    st.error(str(error))
    st.info("First train the model using: python train_model.py")
    st.stop()

uploaded_file = st.file_uploader(
    "Upload a handwritten image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    image_array = np.array(image)

    st.subheader("Original image")
    st.image(image, width=500)

    gray, binary = preprocess_image(image_array)

    st.subheader("Preprocessed image")
    st.image(binary, clamp=True, width=500)

    characters, boxes = segment_characters(binary)

    if not characters:
        st.warning("No characters detected. Try a clearer image.")
    else:
        results = []

        for character in characters:
            try:
                digit, confidence = predict_character(
                    model, character
                )
                results.append((digit, confidence))
            except ValueError:
                continue

        if results:
            recognized = "".join(str(item[0]) for item in results)

            st.subheader("Recognition result")
            st.success(f"Recognized digits: {recognized}")

            st.subheader("Individual predictions")

            for index, (digit, confidence) in enumerate(results):
                st.write(
                    f"Character {index + 1}: {digit} "
                    f"| Confidence: {confidence:.2%}"
                )
        else:
            st.warning("Could not recognize the uploaded characters.")

st.caption(
    "Educational project. This initial version recognizes digits 0-9."
)
''',

    "tests/test_preprocessing.py": '''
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
''',

    "README.md": '''
# Handwritten Digit Recognition System

A beginner-friendly handwritten digit recognition project using
Python, OpenCV, TensorFlow, CNN and Streamlit.

## Features

- Image upload
- Grayscale conversion
- Noise removal
- Image binarization
- Character segmentation
- CNN-based digit recognition
- Confidence scores
- Automated image preprocessing

## Requirements

- Windows 10/11
- Python 3.10-3.12 (recommended)
- VS Code

## Installation

Create and activate a virtual environment:

    python -m venv venv
    venv\\Scripts\\activate

Install packages:

    pip install -r requirements.txt

## Train the CNN model

    python train_model.py

The MNIST dataset downloads automatically through Keras.
The trained model is saved in models/.

## Run the application

    streamlit run app.py

Open the local address displayed in your terminal.

## Run tests

    python -m pytest tests -v

## Dataset

MNIST: https://www.tensorflow.org/datasets/catalog/mnist

## Project limitation

This initial runnable version recognizes digits 0-9.
Alphabet recognition using EMNIST is a planned extension.

## Author

Add your name here.

## License

MIT License
''',

    "LICENSE": '''
MIT License

Copyright (c) 2026

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files, to deal
in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
''',

    "models/.gitkeep": "",
    "samples/.gitkeep": "",
}

def main():
    ROOT.mkdir(exist_ok=True)

    for filename, content in FILES.items():
        path = ROOT / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content.strip() + "\n", encoding="utf-8")

    zip_name = Path("Handwritten_Recognition_Project.zip")

    with zipfile.ZipFile(
        zip_name, "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for path in ROOT.rglob("*"):
            if path.is_file():
                archive.write(path, path.as_posix())

    print("\nPROJECT CREATED SUCCESSFULLY!")
    print("Project folder:", ROOT.resolve())
    print("ZIP file:", zip_name.resolve())
    print("\nNext: Extract ZIP and follow README.md")

if __name__ == "__main__":
    main()
