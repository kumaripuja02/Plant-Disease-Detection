import streamlit as st
import cv2
import numpy as np
import pickle
from PIL import Image

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 Plant Disease Detection System")
st.write("Upload a plant leaf image to predict whether it is healthy or diseased.")

# -----------------------------
# Load trained model
# -----------------------------
@st.cache_resource
def load_model():
    # Replace with your actual trained model path
    with open("model.pkl", "rb") as file:
        model = pickle.load(file)
    return model

model = load_model()

# -----------------------------
# Feature Extraction Function
# -----------------------------
def extract_features(image):
    # Resize image
    image = cv2.resize(image, (256, 256))

    # Convert to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Example feature: mean HSV values
    mean_h = np.mean(hsv[:, :, 0])
    mean_s = np.mean(hsv[:, :, 1])
    mean_v = np.mean(hsv[:, :, 2])

    features = np.array([mean_h, mean_s, mean_v]).reshape(1, -1)
    return features

# -----------------------------
# Prediction Labels
# -----------------------------
labels = {
    0: "Healthy Leaf 🌱",
    1: "Diseased Leaf 🍂"
}

# -----------------------------
# File Upload
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Convert PIL to OpenCV format
    image_np = np.array(image)
    image_cv = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    # Extract features
    features = extract_features(image_cv)

    # Predict
    prediction = model.predict(features)[0]
    result = labels.get(prediction, "Unknown")

    # Display result
    st.subheader("Prediction Result:")
    if prediction == 0:
        st.success(result)
    else:
        st.error(result)

# -----------------------------
# Sidebar Info
# -----------------------------
st.sidebar.header("About")
st.sidebar.info(
    "This app uses machine learning to classify plant leaves as healthy or diseased based on uploaded images."
)

st.sidebar.markdown("### Steps:")
st.sidebar.markdown("1. Upload leaf image")
st.sidebar.markdown("2. Model extracts features")
st.sidebar.markdown("3. Prediction is displayed")
