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
    venv\Scripts\activate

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
