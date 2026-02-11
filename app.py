import streamlit as st
from streamlit_drawable_canvas import st_canvas
from PIL import Image
import numpy as np
import tensorflow as tf
from utils import predict_digit, preprocess_image

# Set page config
st.set_page_config(
    page_title="Handwriting Recognition",
    page_icon="✍️",
    layout="wide"
)

st.title("Handwriting Recognition App ✍️")
st.markdown("""
This app recognizes handwritten digits (0-9) using a Convolutional Neural Network trained on the MNIST dataset.
You can draw a digit, upload an image, or use your webcam.
""")

# Tabs
tab1, tab2, tab3 = st.tabs(["Draw Digit", "Upload Image", "Webcam"])

with tab1:
    st.header("Draw a Digit")
    col1, col2 = st.columns([1, 1])

    with col1:
        # Create a canvas component
        canvas_result = st_canvas(
            fill_color="rgba(255, 165, 0, 0.3)",  # Fixed fill color with some opacity
            stroke_width=20,
            stroke_color="#FFFFFF",
            background_color="#000000",
            update_streamlit=True,
            height=280,
            width=280,
            drawing_mode="freedraw",
            key="canvas",
        )
        st.caption("Draw a digit (0-9) in the box above.")

    with col2:
        if canvas_result.image_data is not None:
            # Get the numpy array (RGBA)
            img_data = canvas_result.image_data

            # Check if the canvas is not empty (sum of RGB channels > 0, since background is black)
            if np.sum(img_data[:, :, :3]) > 0:
                # Convert to PIL Image
                img = Image.fromarray(img_data.astype('uint8'), 'RGBA')

                # Predict (no invert needed as we draw white on black)
                label, confidence, probs = predict_digit(img, invert=False)

                st.metric(label="Predicted Digit", value=str(label))
                st.progress(float(confidence))
                st.write(f"Confidence: {confidence:.2%}")

                # Show probabilities
                st.bar_chart(probs)
            else:
                st.info("Please draw a digit on the canvas.")

with tab2:
    st.header("Upload an Image")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        col1, col2 = st.columns([1, 1])
        with col1:
            image = Image.open(uploaded_file)
            st.image(image, caption='Uploaded Image', use_column_width=True)

        with col2:
            # Checkbox to invert colors if needed
            invert_colors = st.checkbox("Invert Colors (Check if digit is black on white background)", value=True)

            if st.button('Predict Upload'):
                label, confidence, probs = predict_digit(image, invert=invert_colors)

                st.metric(label="Predicted Digit", value=str(label))
                st.progress(float(confidence))
                st.write(f"Confidence: {confidence:.2%}")
                st.bar_chart(probs)

with tab3:
    st.header("Webcam Capture")
    img_file_buffer = st.camera_input("Take a picture")

    if img_file_buffer is not None:
        col1, col2 = st.columns([1, 1])
        with col1:
            # To read image file buffer with OpenCV:
            bytes_data = img_file_buffer.getvalue()
            # cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)

            # Or with PIL
            image = Image.open(img_file_buffer)
            # st.image(image, caption='Captured Image') # st.camera_input already shows the image

        with col2:
            invert_colors_webcam = st.checkbox("Invert Colors (Check if digit is black on white)", value=False, key="webcam_invert")

            if st.button('Predict Webcam'):
                label, confidence, probs = predict_digit(image, invert=invert_colors_webcam)

                st.metric(label="Predicted Digit", value=str(label))
                st.progress(float(confidence))
                st.write(f"Confidence: {confidence:.2%}")
                st.bar_chart(probs)

st.sidebar.markdown("### About")
st.sidebar.info("This app uses a Sequential Neural Network trained on the MNIST dataset to classify handwritten digits.")
