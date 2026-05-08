# CNN + XAI · Clasificación de género en rostros

Aplicación web que clasifica imágenes de rostros (male / female) usando una CNN entrenada desde cero en TensorFlow, y explica visualmente la predicción mediante **Saliency Map** y **Grad-CAM**.

## 🚀 Demo
👉 **[Abrir app en Streamlit Cloud](https://TU-USUARIO-cnn-gender-classifier.streamlit.app)**
*(reemplaza el enlace una vez desplegada)*

## 📁 Estructura del repositorio

```
.
├── streamlit_app.py             # Aplicación principal
├── models/
│   └── model.keras              # Modelo entrenado (≤ 100 MB)
├── requirements.txt             # Dependencias para Streamlit Cloud
├── Laboratorio_CNN_XAI.ipynb    # Notebook de entrenamiento
└── README.md
```

## 🧠 Arquitectura del modelo

CNN secuencial de 3 bloques:
- Conv2D(32, 3×3) + ReLU + MaxPool(2×2)
- Conv2D(64, 3×3) + ReLU + MaxPool(2×2)
- Conv2D(128, 3×3) + ReLU + MaxPool(2×2)
- Flatten → Dense(128, ReLU) → Dropout(0.5) → Dense(1, sigmoid)

Entrenada con `binary_crossentropy` y optimizador Adam.

## 🔬 Técnicas XAI implementadas

| Método | ¿Qué calcula? | ¿Para qué sirve? |
|--------|---------------|------------------|
| **Saliency Map** | Gradiente de la salida respecto a cada píxel de la entrada | Identifica píxeles individuales que más influyen en la predicción |
| **Grad-CAM** | Gradiente de la salida respecto a los mapas de la última capa conv | Identifica regiones espaciales relevantes (más interpretable) |

## 💻 Ejecución local

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## ☁️ Despliegue en Streamlit Cloud

1. Sube este repositorio a GitHub.
2. Ve a [share.streamlit.io](https://share.streamlit.io) e inicia sesión con GitHub.
3. Click en **New app** → selecciona el repo → archivo principal `streamlit_app.py`.
4. Click en **Deploy**.

> ⚠️ Streamlit Cloud limita los archivos a 100 MB. Si tu `model.keras` pesa más, reduce filtros/capas.

## 📚 Dataset

Male and Female Faces Dataset (Ashwin Gupta · Kaggle) — ~5.4k imágenes en 2 clases.
