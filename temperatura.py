# Actividad 5: entrenar el modelo de temperatura y convertirlo a TensorFlow Lite
import os
import warnings

# ocultar los avisos de tensorflow
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")

import numpy as np
import tensorflow as tf

carpeta = os.path.dirname(os.path.abspath(__file__))
ruta_keras = os.path.join(carpeta, "modelo.keras")
ruta_tflite = os.path.join(carpeta, "modelo.tflite")

tf.keras.utils.set_random_seed(42)

# datos: 1000 temperaturas entre 10 y 40
x = np.random.uniform(10, 40, size=(1000, 1)).astype("float32")
y = (x > 25).astype("float32")   # 0 = normal, 1 = alerta

x_entreno, y_entreno = x[:800], y[:800]
x_prueba, y_prueba = x[800:], y[800:]

# la red neuronal
modelo = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1,)),
    tf.keras.layers.Rescaling(1.0, offset=-25.0),
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])

modelo.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

print("Entrenando el modelo (100 epocas)...")
modelo.fit(x_entreno, y_entreno, epochs=100, batch_size=32, verbose=0)

perdida, exactitud = modelo.evaluate(x_prueba, y_prueba, verbose=0)
print("Exactitud con los 200 datos de prueba:", round(exactitud * 100, 2), "%")

modelo.save(ruta_keras)
print("Modelo guardado en modelo.keras")

# convertir a tflite
convertidor = tf.lite.TFLiteConverter.from_keras_model(modelo)
modelo_tflite = convertidor.convert()
with open(ruta_tflite, "wb") as f:
    f.write(modelo_tflite)
print("Modelo guardado en modelo.tflite")

# resultados juntos
print()
print("=" * 40)
print("RESULTADOS DEL MODELO")
print("Exactitud (200 datos de evaluacion):", round(exactitud * 100, 2), "%")
print("Tamano de modelo.tflite:", os.path.getsize(ruta_tflite), "bytes")
print("=" * 40)

# probar el modelo tflite
interprete = tf.lite.Interpreter(model_path=ruta_tflite)
interprete.allocate_tensors()
entrada = interprete.get_input_details()[0]
salida = interprete.get_output_details()[0]

pruebas = [15, 20, 24.9, 25, 25.1, 30, 40]
aciertos = 0

print()
print("Prueba con el modelo TFLite")
print("Temp (C) | Probabilidad | Estado  | Esperada | Predicha | Resultado")
print("-" * 68)
for t in pruebas:
    dato = np.array([[t]], dtype="float32")
    interprete.set_tensor(entrada["index"], dato)
    interprete.invoke()
    prob = float(interprete.get_tensor(salida["index"])[0][0])

    predicha = 1 if prob >= 0.5 else 0
    esperada = 1 if t > 25 else 0
    estado = "ALERTA" if predicha == 1 else "NORMAL"
    if predicha == esperada:
        resultado = "acierto"
        aciertos = aciertos + 1
    else:
        resultado = "error"

    print(f"{t:8} | {prob:12.4f} | {estado:7} | {esperada:8} | {predicha:8} | {resultado}")

print("-" * 68)
print("Aciertos:", aciertos, "de", len(pruebas))
