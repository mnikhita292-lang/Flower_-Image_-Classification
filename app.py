
import streamlit as st
import cv2
import numpy as np
import joblib
from skimage.feature import graycomatrix, graycoprops
from PIL import Image

# Load trained model
model = joblib.load("flower_classification_model.pkl")

st.title("🌸 Flower Classification System")

st.write(
    "AI-Based Flower Image Classification "
    "using Image Processing and Machine Learning"
)

uploaded_file = st.file_uploader(
    "Upload a flower image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Flower",
        use_container_width=True
    )

    rgb = np.array(image)
    rgb = cv2.resize(rgb, (64, 64))

    # Colour features
    mean_color = np.mean(rgb, axis=(0, 1))
    std_color = np.std(rgb, axis=(0, 1))

    # Grayscale conversion
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = (gray // 8).astype(np.uint8)

    # Texture features
    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0],
        levels=32,
        symmetric=True,
        normed=True
    )

    contrast = graycoprops(glcm, "contrast")[0, 0]
    homogeneity = graycoprops(glcm, "homogeneity")[0, 0]
    energy = graycoprops(glcm, "energy")[0, 0]
    correlation = graycoprops(glcm, "correlation")[0, 0]

    features = list(mean_color) + list(std_color) + [
        contrast,
        homogeneity,
        energy,
        correlation
    ]

    if st.button("Predict Flower"):

        prediction = model.predict([features])

        st.success(
            "Predicted Flower: " + prediction[0]
        )
