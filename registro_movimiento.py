# Actividad 4: registrar eventos de movimiento y generar reporte
import os
from datetime import datetime
import cv2
import pandas as pd
from bokeh.plotting import figure, output_file, show
from bokeh.models import HoverTool, ColumnDataSource

carpeta = os.path.dirname(os.path.abspath(__file__))
ruta_csv = os.path.join(carpeta, "movimiento.csv")
ruta_html = os.path.join(carpeta, "reporte_movimiento.html")

cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("No se pudo abrir la camara. Revisa que este conectada y libre.")
    raise SystemExit

fondo = None
area_minima = 5000
ancho_ventana = 480

eventos = []          # aqui se guardan los intervalos
hay_movimiento = False
inicio = None
fotogramas_espera = 60   # la camara se ajusta a la luz al inicio
contador = 0

print("Registrando movimiento. R toma un nuevo fondo, Q para terminar")
print("Genera al menos 3 eventos separados para la prueba")

try:
    while True:
        ok, frame = cam.read()
        if not ok:
            print("No se pudo leer la camara")
            break

        alto, ancho = frame.shape[:2]
        frame = cv2.resize(frame, (ancho_ventana, round(alto * ancho_ventana / ancho)))

        # esperar a que la camara se estabilice
        if contador < fotogramas_espera:
            contador = contador + 1
            cv2.putText(frame, "Ajustando camara...", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("Registro de movimiento", frame)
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

        movimiento_ahora = False
        mayor = 0   # area del contorno mas grande
        for c in contornos:
            area = cv2.contourArea(c)
            if area > mayor:
                mayor = area
            if area < area_minima:
                continue
            movimiento_ahora = True
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # empieza un evento
        if movimiento_ahora and not hay_movimiento:
            inicio = datetime.now()
            hay_movimiento = True
            print("Inicio de movimiento:", inicio.strftime("%H:%M:%S"))

        # termina un evento
        if not movimiento_ahora and hay_movimiento:
            fin = datetime.now()
            eventos.append({"inicio": inicio, "fin": fin})
            hay_movimiento = False
            print("Fin de movimiento:", fin.strftime("%H:%M:%S"))

        # estado y hora en pantalla
        if movimiento_ahora:
            texto = "MOVIMIENTO DETECTADO"
            color = (0, 0, 255)
        else:
            texto = "SIN MOVIMIENTO"
            color = (0, 255, 0)
        cv2.putText(frame, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        ahora = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        cv2.putText(frame, "R: nuevo fondo   Q: salir", (10, frame.shape[0] - 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, ahora, (10, frame.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, "Contorno mayor: " + str(int(mayor)), (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        cv2.imshow("Registro de movimiento", frame)
        cv2.imshow("Mascara", mascara)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q") or tecla == ord("Q"):
            break
        if tecla == ord("r") or tecla == ord("R"):
            # si habia un evento activo, lo cierro antes
            if hay_movimiento:
                fin = datetime.now()
                eventos.append({"inicio": inicio, "fin": fin})
                hay_movimiento = False
                print("Fin de movimiento:", fin.strftime("%H:%M:%S"))
            fondo = suave.copy()
            print("Nuevo fondo guardado")

except KeyboardInterrupt:
    print("Se detuvo con Ctrl+C")

finally:
    # si se cerro durante un evento, lo cierro aqui
    if hay_movimiento:
        eventos.append({"inicio": inicio, "fin": datetime.now()})
    cam.release()
    cv2.destroyAllWindows()
    print("Camara liberada")

# armar la tabla
for e in eventos:
    e["segundos"] = round((e["fin"] - e["inicio"]).total_seconds(), 2)
tabla = pd.DataFrame(eventos, columns=["inicio", "fin", "segundos"])
tabla.to_csv(ruta_csv, index=False)

print()
print("Eventos registrados:")
print(tabla.to_string(index=False))
print("Total de eventos:", len(tabla))
print("Datos guardados en movimiento.csv")

if len(tabla) == 0:
    print("No hubo eventos de movimiento, no se genera el grafico")
else:
    tabla["inicio_txt"] = tabla["inicio"].dt.strftime("%H:%M:%S")
    tabla["fin_txt"] = tabla["fin"].dt.strftime("%H:%M:%S")
    datos = ColumnDataSource(tabla)

    output_file(ruta_html, mode="inline")
    grafico = figure(x_axis_type="datetime", height=250, width=800,
                     title="Eventos de movimiento detectados")
    grafico.yaxis.visible = False
    grafico.ygrid.grid_line_color = None
    grafico.quad(left="inicio", right="fin", bottom=0, top=1, source=datos,
                 color="green", alpha=0.7)

    hover = HoverTool(tooltips=[("Inicio", "@inicio_txt"),
                                ("Fin", "@fin_txt"),
                                ("Duracion", "@segundos s")])
    grafico.add_tools(hover)
    show(grafico)
    print("Reporte generado en reporte_movimiento.html")
