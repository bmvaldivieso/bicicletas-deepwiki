# Detector de Bicicletas (YOLOv8)

Proyecto para entrenar y detectar bicicletas usando YOLOv8.

## Estructura del Proyecto

- `red_neuronal/train_bicicletas.py`: Script para entrenar el modelo.
- `red_neuronal/detect_bicicletas.py`: Script para detectar bicicletas en imágenes o videos.
- `red_neuronal/bicicletas/data.yaml`: Configuración del dataset.
- `red_neuronal/imagenes/train/`: Imágenes de entrenamiento.
- `red_neuronal/imagenes/val/`: Imágenes de validación.

## Preparación

1. Asegúrate de que las imágenes estén en:
   - `red_neuronal/imagenes/train/`
   - `red_neuronal/imagenes/val/`

2. Crea etiquetas YOLO correspondientes en:
   - `red_neuronal/imagenes/train/` (archivos .txt con el mismo nombre que las imágenes)
   - `red_neuronal/imagenes/val/` (archivos .txt con el mismo nombre que las imágenes)

   Nota: Las etiquetas deben estar en formato YOLO (clase x_center y_center width height).

## Entrenamiento

Ejecuta el script de entrenamiento:

```bash
cd red_neuronal
python train_bicicletas.py
```

Esto entrenará el modelo y guardará los pesos en `runs/detect/detector_bicicletas/weights/`.

## Detección

Después del entrenamiento, usa el script de detección:

```python
from detect_bicicletas import detectar_bicicletas_imagen, detectar_bicicletas_video

# Para detectar en una imagen
detectar_bicicletas_imagen("ruta/a/tu/imagen.jpg")

# Para detectar en un video
detectar_bicicletas_video("ruta/a/tu/video.mp4")
```

O ejecuta directamente:

```bash
python detect_bicicletas.py
```

Y modifica el script para especificar la ruta de la imagen o video.
