import streamlit as st
import pandas as pd
import joblib

# -------------------------------
# Cargar el modelo entrenado
# -------------------------------
@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    return model

model = load_model()

# -------------------------------
# Título
# -------------------------------
st.title("Predicción de Metaplasia – Modelo AutoGluon")

st.write("Introduce los valores de cada variable para obtener la predicción del modelo.")

# -------------------------------
# Lista de variables predictoras
# -------------------------------
features = [
    "EDAD",
    "PUNTAJE TEST",
    "Profundidad G.Cronica",
    "Grado G.cronica",
    "Act. Inflamatoria",
    "Grado Act. Inflamatoria",
    "Daño mucinoso",
    "Grado de Daño mucinosos",
    "Extension de Daño Mucinoso",
    "Numero de Foliculos linfoides"
]

# Diccionario para almacenar inputs
inputs = {}

# Crear cuadro numérico para cada variable
st.subheader("Ingresar valores")

for feature in features:
    inputs[feature] = st.number_input(
        label=feature,
        step=1.0,
        format="%.3f"
    )

# Convertir a DataFrame
input_df = pd.DataFrame([inputs])

# -------------------------------
# Botón de predicción
# -------------------------------
if st.button("Predecir Metaplasia"):
    prediction = model.predict(input_df)[0]

    st.subheader("Resultado de la Predicción")
    st.write(f"**Metaplasia predicha:** {prediction}")

