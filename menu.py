# Menu principal del reto integrador
import os
import sys
import subprocess

carpeta = os.path.dirname(os.path.abspath(__file__))

opciones = {
    "1": ("Procesar imagen", "app.py"),
    "2": ("Detectar rostros en fotografia", "rostros.py"),
    "3": ("Capturar video", "camara.py"),
    "4": ("Detectar rostros en vivo", "camara_rostros.py"),
    "5": ("Detectar movimiento", "movimiento.py"),
    "6": ("Registrar eventos y generar reporte", "registro_movimiento.py"),
    "7": ("Entrenar y convertir modelo", "temperatura.py"),
    "8": ("Monitor inteligente virtual", "monitor_virtual.py"),
}

while True:
    print()
    print("=" * 45)
    print("  RETO INTEGRADOR - MONITOREO INTELIGENTE")
    print("=" * 45)
    for numero in opciones:
        print(" " + numero + ". " + opciones[numero][0])
    print(" 0. Salir")

    try:
        eleccion = input("Elige una opcion: ").strip()
    except (KeyboardInterrupt, EOFError):
        print()
        print("Saliendo del menu")
        break

    if eleccion == "0":
        print("Hasta luego")
        break

    if eleccion not in opciones:
        print("Opcion no valida")
        continue

    nombre, archivo = opciones[eleccion]
    ruta = os.path.join(carpeta, archivo)

    if not os.path.exists(ruta):
        print("No se encontro el archivo", archivo)
        continue

    # revisar que existan las fotos y el modelo
    if archivo == "app.py" and not os.path.exists(os.path.join(carpeta, "foto.jpg")):
        print("Falta foto.jpg en la carpeta")
        continue
    if archivo == "rostros.py" and not os.path.exists(os.path.join(carpeta, "rostros.jpg")):
        print("Falta rostros.jpg en la carpeta")
        continue
    if archivo == "monitor_virtual.py" and not os.path.exists(os.path.join(carpeta, "modelo.tflite")):
        print("Falta modelo.tflite. Primero usa la opcion 7")
        continue

    print("Abriendo:", nombre)
    try:
        subprocess.run([sys.executable, ruta], cwd=carpeta)
    except KeyboardInterrupt:
        print()
        print("Se interrumpio el modulo, volviendo al menu")
    print("Volviste al menu")
