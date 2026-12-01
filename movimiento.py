# Actividad 3: detectar movimiento con la camara
import cv2

cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("No se pudo abrir la camara. Revisa que este conectada y libre.")
    raise SystemExit

fondo = None
area_minima = 5000
ancho_ventana = 480
fotogramas_espera = 60   # la camara se ajusta a la luz al inicio
contador = 0

print("Detectando movimiento. R toma un nuevo fondo, Q para salir")

try:
    while True:
        ok, frame = cam.read()
        if not ok:
            print("No se pudo leer la camara")
            break

        # achicar el fotograma
        alto, ancho = frame.shape[:2]
        frame = cv2.resize(frame, (ancho_ventana, round(alto * ancho_ventana / ancho)))

        # esperar a que la camara se estabilice
        if contador < fotogramas_espera:
            contador = contador + 1
            cv2.putText(frame, "Ajustando camara...", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("Camara", frame)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("q") or tecla == ord("Q"):
                break
            continue

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        suave = cv2.GaussianBlur(gris, (21, 21), 0)

        # guardar el fondo despues de la espera
        if fondo is None:
            fondo = suave.copy()
            print("Fondo guardado")
            continue

        diferencia = cv2.absdiff(fondo, suave)
        _, mascara = cv2.threshold(diferencia, 30, 255, cv2.THRESH_BINARY)
        mascara = cv2.dilate(mascara, None, iterations=2)

        contornos, _ = cv2.findContours(mascara.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        mayor = 0   # area del contorno mas grande
        for c in contornos:
            area = cv2.contourArea(c)
            if area > mayor:
                mayor = area
            if area < area_minima:
                continue
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # texto de ayuda y area mas grande
        cv2.putText(frame, "R: nuevo fondo   Q: salir", (10, frame.shape[0] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, "Contorno mayor: " + str(int(mayor)), (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        cv2.imshow("Camara", frame)
        cv2.imshow("Mascara", mascara)
        cv2.imshow("Gris", suave)
        cv2.imshow("Diferencia", diferencia)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q") or tecla == ord("Q"):
            break
        if tecla == ord("r") or tecla == ord("R"):
            fondo = suave.copy()
            print("Nuevo fondo guardado")
finally:
    cam.release()
    cv2.destroyAllWindows()
    print("Camara liberada")
