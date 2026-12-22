
import streamlit as st
import cv2
import numpy as np
import joblib
from skimage.feature import graycomatrix, graycoprops
from PIL import Image

st.set_page_config(
    page_title="Flower Classification System",
    page_icon="🌸",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("flower_classification_model.pkl")

model = load_model()

flower_info = {
    "daisy": "Daisy is a flowering plant with a yellow centre and white petals.",
    "dandelion": "Dandelion is a yellow flowering plant with a seed head.",
    "rose": "Rose is known for its colourful petals and fragrance.",
    "sunflower": "Sunflower is known for its large head and bright yellow petals.",
    "tulip": "Tulip is a spring flower with smooth, cup-shaped petals."
}

st.title("🌸 AI-Based Flower Classification System")

st.write(
    "An intelligent image processing and machine learning "
    "application for identifying flower categories."
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload a flower image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    original = np.array(image)

    # Resize for feature extraction
    rgb = cv2.resize(original, (64, 64))

    # Grayscale processing
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_quantized = (gray // 8).astype(np.uint8)

    # Edge detection
    edges = cv2.Canny(gray, 100, 200)

    # Display processing results
    st.subheader("Image Processing Results")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.image(original, caption="Original Image",
                 use_container_width=True)

    with c2:
        st.image(gray, caption="Grayscale Image",
                 use_container_width=True,
                 clamp=True)

    with c3:
        st.image(edges, caption="Edge Detection",
                 use_container_width=True,
                 clamp=True)

    # Colour features
    mean_color = np.mean(rgb, axis=(0, 1))
    std_color = np.std(rgb, axis=(0, 1))

    # Texture features
    glcm = graycomatrix(
        gray_quantized,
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
        contrast, homogeneity, energy, correlation
    ]

    st.divider()

    if st.button("🔍 Predict Flower", type="primary"):

        prediction = model.predict([features])[0]

        st.subheader("Classification Result")

        st.success(
            f"Predicted Flower: {str(prediction).title()}"
        )

        st.info(
            flower_info.get(
                str(prediction).lower(),
                "Flower category identified by the model."
            )
        )

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba([features])[0]

            confidence = np.max(probabilities) * 100

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.subheader("Prediction Analysis")

            results = {
                str(name).title(): float(probability) * 100
                for name, probability in zip(
                    model.classes_, probabilities
                )
            }

            st.bar_chart(results)

st.divider()

st.markdown(
    """
    ### About This Project

    - Image Acquisition
    - Image Preprocessing
    - Frequency Analysis
    - Image Segmentation
    - Feature Extraction
    - Machine Learning Classification

    **Technologies:** Python | OpenCV | NumPy |
    Scikit-image | Scikit-learn | Streamlit
    """
)
