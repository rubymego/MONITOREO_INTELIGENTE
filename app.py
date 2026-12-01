# Actividad 1: procesar una imagen
import os
import cv2

carpeta = os.path.dirname(os.path.abspath(__file__))
ruta_foto = os.path.join(carpeta, "foto.jpg")
ruta_gris = os.path.join(carpeta, "foto_gris.jpg")

# cargar la foto
imagen = cv2.imread(ruta_foto)
if imagen is None:
    raise FileNotFoundError("No se encontro foto.jpg en la carpeta: " + carpeta)

alto, ancho, canales = imagen.shape
print("Dimensiones de la imagen:")
print("Alto:", alto, "px")
print("Ancho:", ancho, "px")
print("Canales:", canales)

# pasar a escala de grises
gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

# cambiar el ancho a 480 sin deformar
nuevo_ancho = 480
nuevo_alto = round(alto * nuevo_ancho / ancho)
original_chica = cv2.resize(imagen, (nuevo_ancho, nuevo_alto))
gris_chica = cv2.resize(gris, (nuevo_ancho, nuevo_alto))
print("Nuevo tamano:", nuevo_ancho, "x", nuevo_alto)

cv2.imwrite(ruta_gris, gris_chica)
print("Imagen guardada en foto_gris.jpg")

cv2.imshow("Original", original_chica)
cv2.imshow("Escala de grises", gris_chica)
print("Presiona Q para cerrar")

while True:
    tecla = cv2.waitKey(100) & 0xFF
    if tecla == ord("q") or tecla == ord("Q"):
        break
    # si cierran las ventanas con la X
    if cv2.getWindowProperty("Original", cv2.WND_PROP_VISIBLE) < 1:
        break

cv2.destroyAllWindows()
