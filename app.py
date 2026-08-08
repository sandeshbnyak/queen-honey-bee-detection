import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(
    page_title="Queen Bee Detector",
    page_icon="🐝",
    layout="wide"
)

st.title("🐝 Queen Bee Detection")
st.write("Upload an image to detect queen bees using your trained YOLOv8 model.")

# Load model
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

confidence = st.sidebar.slider(
    "Confidence Threshold",
    0.10,
    1.00,
    0.55,
    0.05
)

uploaded_file = st.file_uploader(
    "Upload a bee image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        image.save(tmp.name)

        results = model.predict(
            source=tmp.name,
            conf=confidence,
            save=False
        )

    result = results[0]

    annotated = result.plot()

    with col2:
        st.subheader("Detection Result")
        st.image(annotated, channels="BGR", use_container_width=True)

    st.markdown("---")

    boxes = result.boxes

    if len(boxes) == 0:
        st.error("❌ No Queen Bee Detected")
    else:
        st.success(f"✅ Queen Bee Detected: {len(boxes)}")

        for i, box in enumerate(boxes):
            conf = float(box.conf)
            st.write(f"Detection {i+1}: Confidence = {conf:.2%}")