# Actividad 6: monitor inteligente con sensor virtual y modelo TFLite
import os
import time
import random
import warnings
from datetime import datetime

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")

import cv2
import numpy as np
import tensorflow as tf

carpeta = os.path.dirname(os.path.abspath(__file__))
ruta_tflite = os.path.join(carpeta, "modelo.tflite")
carpeta_evidencias = os.path.join(carpeta, "evidencias")

ANCHO = 900
ALTO = 550
ESCALA = 0.65
LIMITE = 25.0
VENTANA = "Monitor inteligente"


def predecir(interprete, entrada, salida, temperatura):
    # solo la temperatura entra al modelo
    dato = np.array([[temperatura]], dtype="float32")
    interprete.set_tensor(entrada["index"], dato)
    interprete.invoke()
    return float(interprete.get_tensor(salida["index"])[0][0])


def dibujar_panel(lectura, temperatura, humedad, prob, automatico):
    alerta = prob >= 0.5
    if alerta:
        fondo = (25, 25, 170)
        estado = "ALERTA: TEMPERATURA EXCESIVA"
    else:
        fondo = (20, 140, 35)
        estado = "TEMPERATURA NORMAL"

    panel = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)
    panel[:] = fondo
    blanco = (255, 255, 255)
    letra = cv2.FONT_HERSHEY_SIMPLEX

    # titulos
    cv2.putText(panel, "SENATI - MONITOREO INTELIGENTE", (30, 50), letra, 1.1, blanco, 2)
    cv2.putText(panel, "TensorFlow Lite + Sensor virtual", (30, 85), letra, 0.7, blanco, 1)
    cv2.putText(panel, "Lectura N: " + str(lectura), (680, 85), letra, 0.6, blanco, 1)
    cv2.line(panel, (30, 100), (870, 100), blanco, 1)

    # temperatura grande y humedad
    cv2.putText(panel, f"{temperatura:.1f} C", (30, 200), letra, 2.8, blanco, 5)
    cv2.putText(panel, f"Humedad: {humedad:.1f} %", (30, 250), letra, 0.9, blanco, 2)
    cv2.putText(panel, estado, (30, 300), letra, 0.9, blanco, 2)

    # barra de temperatura de 10 a 40
    x1, x2, y1, y2 = 30, 600, 340, 375
    cv2.rectangle(panel, (x1, y1), (x2, y2), (60, 60, 60), -1)
    relleno = int(x1 + (temperatura - 10) / 30 * (x2 - x1))
    cv2.rectangle(panel, (x1, y1), (relleno, y2), blanco, -1)
    cv2.rectangle(panel, (x1, y1), (x2, y2), blanco, 2)
    marca = int(x1 + (LIMITE - 10) / 30 * (x2 - x1))
    cv2.line(panel, (marca, y1 - 10), (marca, y2 + 10), (0, 255, 255), 3)
    cv2.putText(panel, "25 C", (marca - 20, y2 + 30), letra, 0.5, (0, 255, 255), 1)
    cv2.putText(panel, "10", (x1, y2 + 30), letra, 0.5, blanco, 1)
    cv2.putText(panel, "40", (x2 - 20, y2 + 30), letra, 0.5, blanco, 1)

    cv2.putText(panel, f"Prob. alerta: {prob * 100:.1f}%", (30, 450), letra, 0.8, blanco, 2)

    # LED virtual
    if alerta:
        cv2.circle(panel, (760, 220), 55, (0, 0, 255), -1)
        texto_led = "LED ON"
    else:
        cv2.circle(panel, (760, 220), 55, (40, 40, 40), -1)
        texto_led = "LED OFF"
    cv2.circle(panel, (760, 220), 55, blanco, 3)
    cv2.putText(panel, texto_led, (712, 310), letra, 0.8, blanco, 2)

    # modo y controles
    if automatico:
        modo = "AUTOMATICO"
    else:
        modo = "MANUAL"
    cv2.putText(panel, "Modo: " + modo, (650, 450), letra, 0.7, blanco, 2)
    cv2.putText(panel, "W/S: subir/bajar  A: modo  G: guardar  Q: salir",
                (30, 520), letra, 0.55, blanco, 1)
    return panel


if __name__ == "__main__":
    if not os.path.exists(ruta_tflite):
        print("No se encontro modelo.tflite")
        print("Primero ejecuta temperatura.py para entrenar y convertir el modelo")
        raise SystemExit

    interprete = tf.lite.Interpreter(model_path=ruta_tflite)
    interprete.allocate_tensors()
    entrada = interprete.get_input_details()[0]
    salida = interprete.get_output_details()[0]

    os.makedirs(carpeta_evidencias, exist_ok=True)

    temperatura = 23.0
    humedad = 50.0
    automatico = True
    lectura = 1
    ultimo = time.time()

    print("Monitor iniciado")
    print("W sube, S baja, A cambia el modo, G guarda evidencia, Q sale")

    cv2.namedWindow(VENTANA)
    try:
        while True:
            # cada segundo el sensor virtual da una nueva lectura
            if time.time() - ultimo >= 1:
                ultimo = time.time()
                lectura = lectura + 1
                if automatico:
                    temperatura = temperatura + random.uniform(-0.4, 0.6)
                humedad = humedad + random.uniform(-1, 1)

            temperatura = min(max(temperatura, 10), 40)
            humedad = min(max(humedad, 20), 90)

            prob = predecir(interprete, entrada, salida, temperatura)
            panel = dibujar_panel(lectura, temperatura, humedad, prob, automatico)

            # mostrar el panel reducido al 65 %
            chico = cv2.resize(panel, (int(ANCHO * ESCALA), int(ALTO * ESCALA)),
                               interpolation=cv2.INTER_AREA)
            cv2.imshow(VENTANA, chico)

            tecla = cv2.waitKey(50) & 0xFF
            if tecla == ord("q") or tecla == ord("Q"):
                break
            elif tecla == ord("w") or tecla == ord("W"):
                temperatura = temperatura + 0.1
                automatico = False
            elif tecla == ord("s") or tecla == ord("S"):
                temperatura = temperatura - 0.1
                automatico = False
            elif tecla == ord("a") or tecla == ord("A"):
                automatico = not automatico
            elif tecla == ord("g") or tecla == ord("G"):
                nombre = "evidencia_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".png"
                cv2.imwrite(os.path.join(carpeta_evidencias, nombre), panel)
                print("Captura guardada:", nombre)

            # si cierran la ventana con la X
            if cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        print("Se detuvo con Ctrl+C")
    finally:
        cv2.destroyAllWindows()
        print("Monitor cerrado")
