import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# =====================================
# EJERCICIO 1. PREDICCION DEL TIEMPO DE ENTREGA DE PEDIDOS
# =====================================

# =====================================
# 1. DATOS DE ENTRENAMIENTO (con Pandas)
# =====================================
datos = {
    "distancia": [2, 4, 6, 8, 10, 12, 14, 16],
    "tiempo": [12, 18, 25, 30, 38, 43, 50, 55]
}
df = pd.DataFrame(datos)
print("DATOS DE ENTRENAMIENTO")
print(df)

# =====================================
# 2. IDENTIFICACION DE VARIABLES
# =====================================
X = df[["distancia"]]  # variable independiente: distancia (km)
y = df["tiempo"]       # variable dependiente: tiempo de entrega (min)

# =====================================
# 3. CREAR Y 4. ENTRENAR EL MODELO
# =====================================
modelo = LinearRegression()
modelo.fit(X, y)

m = modelo.coef_[0]
b = modelo.intercept_
print("\nPendiente (m):", round(m, 4))
print("Intercepto (b):", round(b, 4))

# =====================================
# 5. ECUACION DE LA RECTA
# =====================================
print(f"Ecuacion: tiempo = {b:.2f} + {m:.2f} * distancia")

# =====================================
# 6. EVALUACION DEL MODELO
# =====================================
y_pred = modelo.predict(X)
print("\nR2:", round(r2_score(y, y_pred), 4))
print("MAE:", round(mean_absolute_error(y, y_pred), 4), "minutos")

# =====================================
# 7. PREDICCION PARA 20 KM
# =====================================
nuevo = pd.DataFrame({"distancia": [20]})
prediccion = modelo.predict(nuevo)[0]
print("\nTiempo estimado para 20 km:", round(prediccion, 2), "minutos")

# =====================================
# 8. GRAFICA DE DISPERSION Y RECTA
# =====================================
plt.scatter(df["distancia"], df["tiempo"], label="Datos reales")
plt.plot(df["distancia"], y_pred, color="red", label="Linea de regresion")
plt.xlabel("Distancia (km)")
plt.ylabel("Tiempo de entrega (minutos)")
plt.title("Regresion lineal: distancia vs tiempo de entrega")
plt.legend()
plt.grid(True)
plt.savefig("grafica_regresion.png")
plt.show()  # cierra la ventana para continuar

# =====================================
# 9. GUARDAR EL MODELO ENTRENADO
# =====================================
joblib.dump(modelo, "modelo_entregas.pkl")
print("\nModelo guardado como modelo_entregas.pkl")
