# Capturar video de la camara en tiempo real
import cv2

cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("No se pudo abrir la camara. Revisa que este conectada y libre.")
    raise SystemExit

print("Camara abierta. Presiona Q para salir")

try:
    while True:
        ok, frame = cam.read()
        if not ok:
            print("No se pudo leer la camara")
            break

        # achicar la imagen para que la ventana no sea grande
        alto, ancho = frame.shape[:2]
        if ancho > 640:
            frame = cv2.resize(frame, (640, round(alto * 640 / ancho)))

        cv2.imshow("Camara", frame)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q") or tecla == ord("Q"):
            break
finally:
    cam.release()
    cv2.destroyAllWindows()
    print("Camara liberada")
