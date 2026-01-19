from ultralytics import YOLO
import cv2

# Cargar el modelo pre-entrenado (YOLOv8s para mejor detección de objetos lejanos)
model = YOLO("yolov8s.pt")

# Función para detectar bicicletas en una imagen
def detectar_bicicletas_imagen(imagen_path):
    results = model(imagen_path)
    results[0].show()  # Mostrar la imagen con detecciones
    return results

# Otra version para videos
def detectar_bicicletas_video(video_path):
    """
    Detecta bicicletas en un video, procesando solo 1 de cada 3 frames
    para acelerar la reproducción.
    """
    cap = cv2.VideoCapture(video_path)
    frame_skip = 3   # procesar solo 1 de cada 3 frames
    count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        count += 1
        if count % frame_skip != 0:
            continue  # saltar este frame

        # Detección con YOLO
        results = model.track(
            frame,
            classes=[1],       # clase bicicleta
            conf=0.2,          # confianza mínima
            persist=True,
            max_det=10         # máximo de detecciones
        )

        # Dibujar resultados
        annotated_frame = results[0].plot(line_width=3)
        cv2.imshow('Detección Mejorada de Bicicletas', annotated_frame)

        # Salir con la tecla 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    

# Ejemplo de uso
if __name__ == "__main__":
    # Detectar solo en un video con mejoras
    # detectar_bicicletas_video("red_neuronal/imagenes/val/WhatsApp Video 2026-01-03 at 22.45.01.mp4")

    # print("Ejecuta detectar_bicicletas_video('ruta/video') para detectar bicicletas.")

     # Detectar en un video
    detectar_bicicletas_video("imagenes/val/mexico.webm")

    print("Ejecuta detectar_bicicletas_imagen('ruta/imagen') o detectar_bicicletas_video('ruta/video') para detectar bicicletas.")

