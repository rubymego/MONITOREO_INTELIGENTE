# Reto integrador: visión artificial y monitoreo inteligente

Proyecto del curso de SENATI (instructor Ing. Darwin Uzuriaga Claudio).
Usa OpenCV para procesar imágenes, detectar rostros y detectar movimiento, y un modelo de TensorFlow Lite para un monitor de temperatura con un sensor virtual (la temperatura y la humedad son simuladas, no se usa Arduino).

## Requisitos

- Python 3.12
- Cámara web (solo para las opciones 3, 4, 5 y 6)

## Cómo ejecutarlo

```
git clone https://github.com/rubymego/MONITOREO_INTELIGENTE.git
cd MONITOREO_INTELIGENTE
pip install -r requirements.txt
python menu.py
```

Nota: se usa `opencv-python==4.10.0.84` porque las versiones 5.x no traen `CascadeClassifier`.

## Opciones del menú

| Opción | Archivo | Qué hace |
|---|---|---|
| 1 | app.py | Carga foto.jpg, la pasa a gris, la redimensiona y guarda foto_gris.jpg |
| 2 | rostros.py | Detecta rostros en rostros.jpg y guarda rostros_detectados.jpg |
| 3 | camara.py | Muestra la cámara en tiempo real |
| 4 | camara_rostros.py | Detecta rostros en vivo con la cámara |
| 5 | movimiento.py | Detecta movimiento comparando con un fondo |
| 6 | registro_movimiento.py | Registra los eventos de movimiento, guarda movimiento.csv y genera reporte_movimiento.html |
| 7 | temperatura.py | Entrena la red neuronal y la convierte a modelo.tflite |
| 8 | monitor_virtual.py | Panel de monitoreo con sensor virtual y el modelo TFLite |

## Teclas

- **Q**: salir (en todas las ventanas)
- **R**: tomar un nuevo fondo (detección de movimiento)
- **W / S**: subir o bajar la temperatura (monitor, pasa a modo manual)
- **A**: cambiar entre modo automático y manual (monitor)
- **G**: guardar una captura del panel en la carpeta evidencias/ (monitor)

## Resultados

- Exactitud del modelo con 200 datos de evaluación: 100 %
- Tamaño de modelo.tflite: 2572 bytes
- Prueba con 15, 20, 24.9, 25, 25.1, 30 y 40 °C: 6 de 7 aciertos (falla en 25 °C, justo en el límite)

Las respuestas a las preguntas del reto están en EXPLICACIONES.txt.
