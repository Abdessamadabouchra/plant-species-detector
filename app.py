import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError

IMG_SIZE = 160
BASE_DIR = Path(__file__).parent

st.set_page_config(page_title="Plant Species Detector", layout="centered")


@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model(
        BASE_DIR / "best_plant_species_model.keras", compile=False)
    with open(BASE_DIR / "species_labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    return model, labels


model, labels = load_assets()
st.title("Plant Species Classifier")
st.caption("Trained on tf_flowers: daisy, dandelion, roses, sunflowers, tulips.")

# TODO 8: choix entre importer une image et prendre une photo
source = st.radio(
    "Image source",
    ["Upload image", "Take photo"],
    horizontal=False,
)

# TODO 9: selon la source, file_uploader ou camera_input
# Chaque widget a sa propre cle : changer de mode ne garde pas l'ancien resultat.
if source == "Upload image":
    image_file = st.file_uploader(
        "Choose a flower image (JPG or PNG)",
        type=["jpg", "jpeg", "png"],
        key="uploader",
    )
else:
    st.info(
        "Allow camera access when your browser asks. If the camera is blocked "
        "or unavailable, check the site permissions in your browser settings "
        "or switch to **Upload image** above."
    )
    image_file = st.camera_input("Take a photo of a flower", key="camera")

if image_file is not None:
    try:
        image = ImageOps.exif_transpose(Image.open(image_file)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        st.error("Cannot read this image. Try a JPG or PNG.")
        st.stop()

    st.image(image, caption="Input image", width="stretch")
    resized = image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    arr = np.expand_dims(np.array(resized, dtype=np.float32), axis=0)
    probs = model.predict(arr, verbose=0)[0]

    # TODO 7: indices des 3 meilleures classes, ordre decroissant
    top3_idx = np.argsort(probs)[::-1][:3]

    best_idx = int(top3_idx[0])
    best_conf = float(probs[best_idx])
    st.subheader(f"Top Prediction: {labels[best_idx].title()} ({best_conf:.1%})")
    if best_conf < 0.60:
        st.warning("Low confidence: photo may be unclear or outside the 5 classes.")

    st.subheader("Top-3 Species Probabilities")
    chart_data = [{"Species": labels[int(i)].title(),
                   "Probability": float(probs[int(i)])} for i in top3_idx]
    for row in chart_data:
        st.write(f"{row['Species']}: {row['Probability']:.1%}")
    st.bar_chart(chart_data, x="Species", y="Probability",
                 horizontal=True, width="stretch")
