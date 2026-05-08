"""
Aplicación Streamlit: Clasificación de género en rostros con interpretabilidad XAI.
Carga un modelo CNN entrenado y genera Saliency Map + Grad-CAM sobre la imagen subida.
"""
import os
import io
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras import layers, models
from PIL import Image
import cv2
import matplotlib.pyplot as plt

# ============================================================
# Configuración general
# ============================================================
st.set_page_config(
    page_title="CNN + XAI · Clasificación de género",
    page_icon="🧠",
    layout="wide",
)

MODEL_PATH = "models/model.keras"
IMG_SIZE = (224, 224)
CLASS_NAMES = ["female", "male"]   # orden alfabético usado por image_dataset_from_directory

# ============================================================
# Carga del modelo (cacheada)
# ============================================================
@st.cache_resource
def cargar_modelo(path=MODEL_PATH):
    if not os.path.exists(path):
        return None
    modelo = tf.keras.models.load_model(path)

    # En Keras 3 (TF >= 2.16) keras.ops no son rastreables por tf.GradientTape.
    # Extraemos pesos y reconstruimos el forward pass con ops TF nativas.
    layers_info = []
    conv_names = []
    for layer in modelo.layers:
        cls = layer.__class__.__name__
        if cls in ("InputLayer", "Dropout"):
            continue
        if isinstance(layer, layers.Conv2D):
            conv_names.append(layer.name)
            act = getattr(layer.activation, "__name__", "relu")
            layers_info.append({"type": "conv2d", "name": layer.name,
                "kernel": tf.constant(layer.kernel.numpy()),
                "bias": tf.constant(layer.bias.numpy()),
                "padding": layer.padding.upper(), "activation": act})
        elif isinstance(layer, layers.MaxPooling2D):
            layers_info.append({"type": "maxpool", "name": layer.name})
        elif isinstance(layer, layers.Flatten):
            layers_info.append({"type": "flatten", "name": layer.name})
        elif isinstance(layer, layers.Dense):
            act = getattr(layer.activation, "__name__", "linear")
            layers_info.append({"type": "dense", "name": layer.name,
                "kernel": tf.constant(layer.kernel.numpy()),
                "bias": tf.constant(layer.bias.numpy()),
                "activation": act})

    last_conv = conv_names[-1] if conv_names else None
    return modelo, layers_info, last_conv


def raw_forward(x, layers_info):
    intermediates = {}
    for linfo in layers_info:
        if linfo["type"] == "conv2d":
            x = tf.nn.conv2d(x, linfo["kernel"], strides=1, padding=linfo["padding"])
            x = tf.nn.bias_add(x, linfo["bias"])
            if linfo["activation"] == "relu":
                x = tf.nn.relu(x)
        elif linfo["type"] == "maxpool":
            x = tf.nn.max_pool2d(x, ksize=2, strides=2, padding="VALID")
        elif linfo["type"] == "flatten":
            x = tf.reshape(x, [tf.shape(x)[0], -1])
        elif linfo["type"] == "dense":
            x = tf.linalg.matmul(x, linfo["kernel"]) + linfo["bias"]
            if linfo["activation"] == "relu":
                x = tf.nn.relu(x)
            elif linfo["activation"] == "sigmoid":
                x = tf.nn.sigmoid(x)
        intermediates[linfo["name"]] = x
    return x, intermediates

# ============================================================
# Preprocesamiento (mismo del entrenamiento)
# ============================================================
def preprocesar(pil_img, size=IMG_SIZE):
    img = pil_img.convert("RGB").resize(size)
    arr = np.array(img).astype("float32") / 255.0
    return arr

# ============================================================
# Saliency Map
# ============================================================
def saliency_map(layers_info, imagen):
    img_t = tf.constant(imagen[np.newaxis, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(img_t)
        pred, _ = raw_forward(img_t, layers_info)
        p = tf.clip_by_value(pred[:, 0], 1e-7, 1 - 1e-7)
        score = tf.math.log(p / (1 - p))
    grads = tape.gradient(score, img_t)[0].numpy()
    sal = np.max(np.abs(grads), axis=-1)
    sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)
    return sal

# ============================================================
# Grad-CAM
# ============================================================
def grad_cam(layers_info, last_conv, imagen, nombre_capa_conv=None):
    if nombre_capa_conv is None:
        nombre_capa_conv = last_conv
    img_t = tf.constant(imagen[np.newaxis, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(img_t)
        pred, intermediates = raw_forward(img_t, layers_info)
        conv_out = intermediates[nombre_capa_conv]
        tape.watch(conv_out)
        p = tf.clip_by_value(pred[:, 0], 1e-7, 1 - 1e-7)
        score = tf.math.log(p / (1 - p))
    grads = tape.gradient(score, conv_out)[0]
    pesos = tf.reduce_mean(grads, axis=(0, 1))
    cam = tf.reduce_sum(tf.multiply(pesos, conv_out[0]), axis=-1).numpy()
    cam = np.abs(cam)
    cam = cv2.resize(cam, (imagen.shape[1], imagen.shape[0]))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, nombre_capa_conv

# ============================================================
# Helpers de visualización
# ============================================================
def fig_overlay(imagen, mapa, cmap, titulo):
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(imagen)
    ax.imshow(mapa, cmap=cmap, alpha=0.5)
    ax.axis("off")
    ax.set_title(titulo, fontsize=11)
    plt.tight_layout()
    return fig

# ============================================================
# Sidebar
# ============================================================
with st.sidebar:
    st.title("🧠 CNN + XAI")
    st.markdown(
        """
        **Clasificación de género en rostros**
        con interpretabilidad visual.

        - Sube una imagen de un rostro.
        - El modelo predice male / female.
        - Se muestran los mapas **Saliency** y **Grad-CAM**
          que explican la decisión de la red.
        """
    )
    st.divider()
    st.caption("Modelo: CNN secuencial entrenada desde cero.")
    st.caption(f"Entrada: {IMG_SIZE[0]}×{IMG_SIZE[1]} RGB.")
    threshold = st.slider("Umbral de decisión", 0.0, 1.0, 0.5, 0.05)

# ============================================================
# Cuerpo principal
# ============================================================
st.title("Clasificación de género con interpretabilidad")
st.write(
    "Sube una imagen de un rostro y el modelo te dirá la predicción "
    "junto con los mapas de interpretabilidad **Saliency** y **Grad-CAM**."
)

modelo, layers_info, last_conv = cargar_modelo()
if modelo is None:
    st.error(
        f"No se encontró el modelo en `{MODEL_PATH}`. "
        "Asegúrate de subirlo al repositorio."
    )
    st.stop()

uploaded = st.file_uploader(
    "Selecciona una imagen (JPG / PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded is None:
    st.info("👆 Sube una imagen para iniciar el análisis.")
    st.stop()

# ----- Procesamiento -----
pil_img = Image.open(io.BytesIO(uploaded.read()))
img_proc = preprocesar(pil_img)

# ----- Predicción -----
with st.spinner("Clasificando..."):
    prob_male = float(modelo.predict(img_proc[np.newaxis, ...], verbose=0).flatten()[0])
prob_female = 1.0 - prob_male
clase_pred = CLASS_NAMES[1] if prob_male > threshold else CLASS_NAMES[0]
confianza = prob_male if clase_pred == "male" else prob_female

# ----- Layout: imagen + métricas -----
col1, col2 = st.columns([1, 1])
with col1:
    st.subheader("Imagen original")
    st.image(pil_img, use_container_width=True)

with col2:
    st.subheader("Predicción")
    st.metric("Clase predicha", clase_pred.upper(),
              delta=f"{confianza*100:.1f}% confianza")
    st.progress(prob_female, text=f"female: {prob_female*100:.1f}%")
    st.progress(prob_male,   text=f"male:   {prob_male*100:.1f}%")

st.divider()

# ----- Mapas de interpretabilidad -----
st.subheader("Mapas de interpretabilidad")
with st.spinner("Generando Saliency Map y Grad-CAM..."):
    sal = saliency_map(layers_info, img_proc)
    cam, capa_usada = grad_cam(layers_info, last_conv, img_proc)

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("**Imagen original**")
    st.image(img_proc, use_container_width=True, clamp=True)
with c2:
    st.markdown("**Saliency Map**")
    st.pyplot(fig_overlay(img_proc, sal, "hot", "Saliency"), clear_figure=True)
with c3:
    st.markdown(f"**Grad-CAM** _(capa: `{capa_usada}`)_")
    st.pyplot(fig_overlay(img_proc, cam, "jet", "Grad-CAM"), clear_figure=True)

# ----- Interpretación -----
with st.expander("📖 ¿Cómo interpretar estos mapas?"):
    st.markdown(
        """
        - **Saliency Map (rojo/amarillo):** señala los *píxeles* cuya pequeña
          modificación cambiaría más la predicción. Es ruidoso pero detallado.
        - **Grad-CAM (rojo/azul):** señala las *regiones* espaciales de una capa
          convolucional profunda que más activan la decisión. Es más suave y
          semánticamente interpretable.
        - Si la red se concentra en zonas faciales (ojos, mandíbula, pelo) la
          decisión es razonable. Si se enfoca en el fondo o la ropa, podría
          estar aprendiendo **atajos** o **sesgos** del dataset.
        """
    )

st.caption("Hecho con ❤️ usando TensorFlow + Streamlit.")