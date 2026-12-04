from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

# =====================================
# 1. CREAR LA API
# =====================================
app = FastAPI(
    title="API Prediccion de Tiempo de Entrega",
    description="Estima el tiempo de entrega de un pedido (minutos) segun la distancia recorrida (km). Modelo de regresion lineal.",
    version="1.0"
)

# =====================================
# 2. CARGAR EL MODELO ENTRENADO
# =====================================
modelo = joblib.load("modelo_entregas.pkl")
print("Modelo entrenado cargado correctamente")

# =====================================
# 3. DEFINIR LOS DATOS DE ENTRADA
# =====================================
class DatosEntrada(BaseModel):
    distancia: float

# =====================================
# 4. RUTA PRINCIPAL
# =====================================
@app.get("/")
def inicio():
    return {
        "mensaje": "API de prediccion funcionando",
        "documentacion": "/docs",
        "ecuacion": f"tiempo = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * distancia"
    }

# =====================================
# 5. RUTA DE PREDICCION
# =====================================
@app.post("/predecir")
def predecir(datos: DatosEntrada):
    entrada = pd.DataFrame({"distancia": [datos.distancia]})
    prediccion = modelo.predict(entrada)[0]
    return {
        "distancia_km": datos.distancia,
        "tiempo_estimado_minutos": round(float(prediccion), 2)
    }
