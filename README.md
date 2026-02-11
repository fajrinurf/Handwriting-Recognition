# Handwriting Recognition App

This repository contains an interactive web application for recognizing handwritten digits (0-9). The app uses a Convolutional Neural Network (CNN) trained on the MNIST dataset.

## Features

- **Draw Digit:** Draw a digit on the canvas and get a real-time prediction.
- **Upload Image:** Upload an image of a handwritten digit for recognition.
- **Webcam:** Capture a digit using your webcam and recognize it.

## Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/your-username/handwriting-recognition.git
    cd handwriting-recognition
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### Using the Shell Script (Recommended)

Run the following script to install dependencies, train the model, and launch the app:

```bash
./run.sh
```

### Manual Setup

1.  **Train the Model:**
    If you haven't trained the model yet, run:
    ```bash
    python train.py
    ```
    This will download the MNIST dataset, train the model, and save it as `model.h5`.

2.  **Run the App:**
    ```bash
    streamlit run app.py
    ```

## Project Structure

- `app.py`: Streamlit application file.
- `train.py`: Script to train the Keras model.
- `utils.py`: Helper functions for image preprocessing and prediction.
- `model.h5`: Trained Keras model (generated after running `train.py`).
- `requirements.txt`: Python dependencies.
- `run.sh`: Shell script to automate the setup and running process.
- `archive/`: Contains the original Jupyter Notebooks and model.
  - `Live Detect.ipynb`: Original Jupyter Notebook for live detection.
  - `Training.ipynb`: Original Jupyter Notebook for training.
  - `MNIST.model`: Original saved model.

## Technologies Used

- Python
- TensorFlow / Keras
- Streamlit
- OpenCV
- Pillow
- NumPy
