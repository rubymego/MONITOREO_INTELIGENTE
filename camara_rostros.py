# Actividad 2: detectar rostros en video
import os
import cv2

ruta_xml = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
detector = cv2.CascadeClassifier(ruta_xml)
if detector.empty():
    print("No se pudo cargar el archivo Haar Cascade")
    raise SystemExit

cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("No se pudo abrir la camara. Revisa que este conectada y libre.")
    raise SystemExit

print("Detectando rostros. Presiona Q para salir")

try:
    while True:
        ok, frame = cam.read()
        if not ok:
            print("No se pudo leer la camara")
            break

        alto, ancho = frame.shape[:2]
        if ancho > 640:
            frame = cv2.resize(frame, (640, round(alto * 640 / ancho)))

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        caras = detector.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        for (x, y, w, h) in caras:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)

        # contador en pantalla
        cv2.putText(frame, "Rostros: " + str(len(caras)), (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow("Rostros en vivo", frame)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q") or tecla == ord("Q"):
            break
finally:
    cam.release()
    cv2.destroyAllWindows()
    print("Camara liberada")
