from ultralytics import YOLO
import cv2

# Cargar el modelo pre-entrenado (YOLOv8s para mejor detección de objetos lejanos)
model = YOLO("yolov8s.pt")

# Función para detectar bicicletas en una imagen
def detectar_bicicletas_imagen(imagen_path):
    results = model(imagen_path)
    results[0].show()  # Mostrar la imagen con detecciones
    return results

# Función para detectar bicicletas en un video con seguimiento mejorado
def detectar_bicicletas_video(video_path):
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        results = model.track(frame, classes=[1], conf=0.2, persist=True, max_det=10)  # Confianza > 0.2 para detectar objetos más lejanos, máximo 10 detecciones
        annotated_frame = results[0].plot(line_width=3)  # Líneas más gruesas para mejor visualización
        cv2.imshow('Detección Mejorada de Bicicletas', annotated_frame)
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

