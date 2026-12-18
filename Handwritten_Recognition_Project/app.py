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
