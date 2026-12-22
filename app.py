
import streamlit as st
import cv2
import numpy as np
import joblib
from skimage.feature import graycomatrix, graycoprops
from PIL import Image

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Flower Classification System",
    page_icon="🌸",
    layout="wide"
)

# --------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------

@st.cache_resource
def load_model():
    return joblib.load("flower_classification_model.pkl")

model = load_model()

# --------------------------------
# 3. FLOWER INFORMATION
# --------------------------------

flower_info = {
    "daisy": "Daisy is a flowering plant with a yellow centre and white petals.",
    "dandelion": "Dandelion is a yellow flowering plant that later forms a seed head.",
    "rose": "Rose is a popular flowering plant known for its colourful petals.",
    "sunflower": "Sunflower is known for its large flower head and bright yellow petals.",
    "tulip": "Tulip is a spring flower with smooth, cup-shaped petals."
}

# --------------------------------
# 4. APPLICATION TITLE
# --------------------------------

st.title("🌸 AI-Based Flower Classification System")

st.write(
    "Upload a flower image to identify its category "
    "using Image Processing and Machine Learning."
)

st.divider()

# --------------------------------
# 5. IMAGE UPLOAD
# --------------------------------

uploaded_file = st.file_uploader(
    "Upload a flower image",
    type=["jpg", "jpeg", "png"]
)

# --------------------------------
# 6. IMAGE PROCESSING
# --------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Uploaded Flower",
            use_container_width=True
        )

    rgb = np.array(image)
    rgb = cv2.resize(rgb, (64, 64))

    # Colour feature extraction
    mean_color = np.mean(rgb, axis=(0, 1))
    std_color = np.std(rgb, axis=(0, 1))

    # Grayscale conversion
    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    gray = (gray // 8).astype(np.uint8)

    # Texture feature extraction
    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0],
        levels=32,
        symmetric=True,
        normed=True
    )

    contrast = graycoprops(
        glcm, "contrast"
    )[0, 0]

    homogeneity = graycoprops(
        glcm, "homogeneity"
    )[0, 0]

    energy = graycoprops(
        glcm, "energy"
    )[0, 0]

    correlation = graycoprops(
        glcm, "correlation"
    )[0, 0]

    # Combine all features
    features = (
        list(mean_color)
        + list(std_color)
        + [
            contrast,
            homogeneity,
            energy,
            correlation
        ]
    )

    # --------------------------------
    # 7. FLOWER PREDICTION
    # --------------------------------

    if st.button("🔍 Predict Flower"):

        prediction = model.predict([features])[0]

        with col2:

            st.subheader("Classification Result")

            st.success(
                f"Predicted Flower: {str(prediction).title()}"
            )

            st.write("### About the Flower")

            st.info(
                flower_info.get(
                    str(prediction).lower(),
                    "Flower category identified by the model."
                )
            )

            # --------------------------------
            # 8. CONFIDENCE SCORE
            # --------------------------------

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    [features]
                )[0]

                confidence = np.max(probabilities) * 100

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                # --------------------------------
                # 9. PREDICTION BAR CHART
                # --------------------------------

                st.subheader(
                    "Flower Prediction Analysis"
                )

                results = {
                    str(name).title(): float(probability) * 100
                    for name, probability in zip(
                        model.classes_,
                        probabilities
                    )
                }

                st.bar_chart(results)

            else:
                st.warning(
                    "Confidence scores are not supported by this model."
                )

        st.divider()

        st.caption(
            "Developed using Python, OpenCV, "
            "NumPy, Streamlit and Machine Learning."
        )

# --------------------------------
# 10. FOOTER
# --------------------------------

st.divider()

st.markdown(
    """
    **Flower Classification System**

    Image Processing | Feature Extraction |
    Machine Learning | Image Classification
    """
)
