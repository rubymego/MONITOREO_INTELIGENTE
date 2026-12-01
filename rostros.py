# Actividad 2: detectar rostros en una fotografia
import os
import cv2

carpeta = os.path.dirname(os.path.abspath(__file__))
ruta_foto = os.path.join(carpeta, "rostros.jpg")
ruta_salida = os.path.join(carpeta, "rostros_detectados.jpg")

# cargar el clasificador Haar
ruta_xml = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
detector = cv2.CascadeClassifier(ruta_xml)
if detector.empty():
    raise FileNotFoundError("No se pudo cargar el archivo Haar Cascade")

imagen = cv2.imread(ruta_foto)
if imagen is None:
    raise FileNotFoundError("No se encontro rostros.jpg en la carpeta: " + carpeta)

gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

caras = detector.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

# dibujar un rectangulo verde en cada rostro
for (x, y, w, h) in caras:
    cv2.rectangle(imagen, (x, y), (x + w, y + h), (0, 255, 0), 3)

print("Rostros detectados:", len(caras))
cv2.imwrite(ruta_salida, imagen)
print("Resultado guardado en rostros_detectados.jpg")

# achicar solo para mostrar
alto, ancho = imagen.shape[:2]
if ancho > 640:
    imagen = cv2.resize(imagen, (640, round(alto * 640 / ancho)))

cv2.imshow("Rostros detectados", imagen)
print("Presiona Q para cerrar")

while True:
    tecla = cv2.waitKey(100) & 0xFF
    if tecla == ord("q") or tecla == ord("Q"):
        break
    if cv2.getWindowProperty("Rostros detectados", cv2.WND_PROP_VISIBLE) < 1:
        break

cv2.destroyAllWindows()
