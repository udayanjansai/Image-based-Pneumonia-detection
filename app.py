import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import zipfile
import json
import tempfile
import os

# ---------------------------
# Page Config
# ---------------------------

st.set_page_config(
    page_title="AI Pneumonia Detection",
    page_icon="🩺",
    layout="wide"
)

# ---------------------------
# Load Model
# ---------------------------

@st.cache_resource
def load_model():
    model_path = "pneumonia_cnn_model.keras"

    # --------------------------------------------------
    # Patch: some Keras versions save 'quantization_config'
    # in Dense layer configs; older loaders reject it.
    # Strip that key recursively before loading.
    # --------------------------------------------------
    def strip_quantization_config(obj):
        if isinstance(obj, dict):
            obj.pop("quantization_config", None)
            for v in obj.values():
                strip_quantization_config(v)
        elif isinstance(obj, list):
            for item in obj:
                strip_quantization_config(item)
        return obj

    tmp_path = None
    try:
        with zipfile.ZipFile(model_path, "r") as z_in:
            # Patch config.json inside the .keras ZIP
            config = json.loads(z_in.read("config.json").decode("utf-8"))
            strip_quantization_config(config)
            patched_config = json.dumps(config).encode("utf-8")

            # Write patched .keras to a temp file
            tmp_fd, tmp_path = tempfile.mkstemp(suffix=".keras")
            os.close(tmp_fd)
            with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as z_out:
                for item in z_in.infolist():
                    if item.filename == "config.json":
                        z_out.writestr(item, patched_config)
                    else:
                        z_out.writestr(item, z_in.read(item.filename))

        model = tf.keras.models.load_model(tmp_path, compile=False)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    return model

model = load_model()

# ---------------------------
# Title
# ---------------------------

st.title("🩺 AI-Powered Pneumonia Detection")
st.markdown(
"""
Upload a Chest X-Ray image and the AI model will predict:

✅ Normal

❌ Pneumonia
"""
)

# ---------------------------
# File Upload
# ---------------------------

uploaded_file = st.file_uploader(
    "Upload Chest X-Ray Image",
    type=["jpg", "jpeg", "png"]
)

# ---------------------------
# Prediction Function
# ---------------------------

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize((224, 224))

    image = np.array(image)

    image = image / 255.0

    image = np.expand_dims(image, axis=0)

    return image

# ---------------------------
# Predict
# ---------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            image,
            caption="Uploaded X-Ray",
            use_container_width=True
        )

    img = preprocess_image(image)

    prediction = model.predict(img)[0][0]

    with col2:

        st.subheader("Prediction Result")

        if prediction > 0.5:

            confidence = prediction * 100

            st.error("PNEUMONIA DETECTED")

            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

        else:

            confidence = (1 - prediction) * 100

            st.success("NORMAL")

            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

        st.write("---")

        st.write(
            f"Raw Model Score: {prediction:.4f}"
        )

        st.progress(float(prediction))

# ---------------------------
# Sidebar
# ---------------------------

st.sidebar.title("About")

st.sidebar.info(
"""
Deep Learning model trained on
Chest X-Ray images.

Model:
Custom CNN

Classes:
• Normal
• Pneumonia

Framework:
TensorFlow + Streamlit
"""
)