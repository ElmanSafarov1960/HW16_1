import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

st.set_page_config(page_title="Fashion Classifier", layout="wide")

# =============================
# Load history
# =============================
def load_history(path):
    data = np.load(path)
    return {
        "loss": data["loss"],
        "accuracy": data["accuracy"],
        "val_loss": data["val_loss"],
        "val_accuracy": data["val_accuracy"]
    }

history_cnn = load_history("models/history_cnn.npz")
history_vgg = load_history("models/history_vgg.npz")

# =============================
# Load models
# =============================
@st.cache_resource
def load_cnn():
    return tf.keras.models.load_model("models/cnn_fashion.keras", compile=False)

@st.cache_resource
def load_vgg():
    return tf.keras.models.load_model("models/vgg16_fashion.keras", compile=False)

cnn_model = load_cnn()
vgg_model = load_vgg()

# Labels
labels = [
    "T-shirt/top", "Trouser", "Pullover", "Dress",
    "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# =============================
# Predict function
# =============================
def preprocess_cnn(img):
    img = img.convert("L").resize((28,28))
    arr = np.array(img) / 255.0
    return arr.reshape(1,28,28,1)

def preprocess_vgg(img):
    img = img.resize((96,96)).convert("RGB")
    arr = np.array(img) / 255.0
    return arr.reshape(1,96,96,3)

def predict(model_name, img):
    if model_name == "CNN":
        arr = preprocess_cnn(img)
        probs = cnn_model.predict(arr)[0]
    else:
        arr = preprocess_vgg(img)
        probs = vgg_model.predict(arr)[0]

    return probs, np.argmax(probs)

# =============================
# UI
# =============================
st.title("👗 Fashion MNIST: CNN + VGG16 Classifier")

st.header("🔮 Predict clothing item")

model_choice = st.selectbox("Choose model", ["CNN", "VGG16"])

uploaded = st.file_uploader("Upload an image (PNG/JPG)", type=["png", "jpg", "jpeg"])

if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Uploaded Image", width=150)

    probs, pred = predict(model_choice, img)

    st.subheader("Prediction:")
    st.write(f"**Predicted class:** {labels[pred]}")

    # FIX — convert numpy array → dict
    probs_dict = {labels[i]: float(probs[i]) for i in range(10)}
    st.bar_chart(probs_dict)

# =============================
# Training history
# =============================
st.header("📈 Training History")

hist_choice = st.selectbox("Select model history", ["CNN", "VGG16"])

hist = history_cnn if hist_choice == "CNN" else history_vgg

col1, col2 = st.columns(2)

with col1:
    st.subheader("Loss")
    fig, ax = plt.subplots()
    ax.plot(hist["loss"], label="train")
    ax.plot(hist["val_loss"], label="val")
    ax.legend()
    st.pyplot(fig)

with col2:
    st.subheader("Accuracy")
    fig, ax = plt.subplots()
    ax.plot(hist["accuracy"], label="train")
    ax.plot(hist["val_accuracy"], label="val")
    ax.legend()
    st.pyplot(fig)
