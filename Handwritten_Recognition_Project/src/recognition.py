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
