# Taller Regresión Lineal — API de predicción con FastAPI

**Ejercicio elegido:** Ejercicio 1. Predicción del tiempo de entrega de pedidos.

Una empresa de domicilios quiere estimar cuánto tarda en entregar un pedido según la distancia recorrida.

| Pedido | Distancia (km) | Tiempo de entrega (min) |
|---|---|---|
| 1 | 2 | 12 |
| 2 | 4 | 18 |
| 3 | 6 | 25 |
| 4 | 8 | 30 |
| 5 | 10 | 38 |
| 6 | 12 | 43 |
| 7 | 14 | 50 |
| 8 | 16 | 55 |

## Desarrollo de las actividades

1. **Variables:** X (independiente) = distancia en km; Y (dependiente) = tiempo de entrega en minutos.
2. **Conjunto de datos:** se crea un DataFrame de Pandas en `entrenar.py`.
3. **Diagrama de dispersión:** `entrenar.py` lo dibuja con Matplotlib y lo guarda en `grafica_regresion.png`.
4. **Entrenamiento:** `LinearRegression().fit(X, y)`.
5. **Ecuación de la recta:**

   **Ŷ = 5.86 + 3.11 X**  (pendiente m = 3.1131, intercepto b = 5.8571)

6. **Evaluación:** R² = 0.9983 y MAE = 0.51 minutos.
7. **Predicción para 20 km:** ≈ **68.12 minutos**.

![Gráfica](grafica_regresion.png)

### Pregunta de análisis: ¿cómo influye la distancia en el tiempo de entrega?

La relación es positiva y casi perfectamente lineal (R² ≈ 1): cada kilómetro adicional suma en promedio unos 3.11 minutos al tiempo de entrega. El intercepto (≈ 5.86 min) se puede entender como un tiempo fijo que no depende de la distancia, por ejemplo alistar y despachar el pedido. Como los datos van de 2 a 16 km, la predicción para 20 km es una extrapolación y debe tomarse con precaución.

## Estructura del proyecto

```
taller_regrecion/
├── entrenar.py            entrena el modelo y genera el .pkl
├── modelo_entregas.pkl    modelo entrenado (Joblib)
├── main.py                API FastAPI que carga el .pkl
├── requirements.txt       dependencias con versiones fijas
├── render.yaml            configuración de despliegue en Render
└── grafica_regresion.png  gráfica de dispersión y recta
```

## Ejecutar en local

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
python entrenar.py             # opcional: vuelve a generar el .pkl
uvicorn main:app --reload
```

Abrir http://127.0.0.1:8000/docs

## Uso de la API

**POST /predecir**

```json
{ "distancia": 20 }
```

Respuesta:

```json
{ "distancia_km": 20.0, "tiempo_estimado_minutos": 68.12 }
```

## Despliegue en Render

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/DavidGitme/taller_regrecion)

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Variable de entorno `PYTHON_VERSION = 3.13.18` (la misma versión con la que se entrenó el .pkl).

**Enlace de Render:** _pendiente_
