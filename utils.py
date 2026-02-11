import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import normalize
import numpy as np
from PIL import Image, ImageOps

MODEL_PATH = 'model.h5'
_model = None

def get_model():
    global _model
    if _model is None:
        _model = load_model(MODEL_PATH)
    return _model

def preprocess_image(image, invert=True):
    """
    Preprocess the image for prediction.
    :param image: PIL Image or numpy array
    :param invert: Boolean, whether to invert colors (e.g. for black ink on white paper)
    :return: Normalized numpy array of shape (1, 28, 28)
    """
    # Convert to PIL Image if it's a numpy array
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    # Convert to grayscale
    image = image.convert('L')

    # Invert colors if necessary (MNIST is white digit on black background)
    if invert:
        image = ImageOps.invert(image)

    # Resize to 28x28
    image = image.resize((28, 28), Image.Resampling.LANCZOS)

    # Convert to numpy array
    img_array = np.array(image)

    # Reshape to (1, 28, 28) - 1 sample, 28x28 pixels
    # Reproduce exactly what train.py did: normalize(x_train, axis=1)
    img_array = img_array.reshape(1, 28, 28)
    img_array = normalize(img_array, axis=1)

    return img_array

def predict_digit(image, invert=True):
    """
    Predict the digit from an image.
    :param image: Input image
    :param invert: Boolean, whether to invert colors
    :return: predicted_label, confidence, probability_distribution
    """
    model = get_model()
    processed_image = preprocess_image(image, invert=invert)

    predictions = model.predict(processed_image)
    predicted_label = np.argmax(predictions)
    confidence = np.max(predictions)

    return predicted_label, confidence, predictions[0]
