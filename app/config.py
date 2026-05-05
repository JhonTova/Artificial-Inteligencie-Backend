"""
Configuracion central del backend.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent

# ====== MODELO ======
MODEL_PATH = BASE_DIR / "model" / "plant_model_fp16.tflite"
LABELS_PATH = BASE_DIR / "model" / "class_names.txt"
IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.6

# ====== CAMARA ======
CAMERA_TYPE = os.getenv("CAMERA_TYPE", "auto")
CAMERA_USB_INDEX = int(os.getenv("CAMERA_USB_INDEX", "0"))
CAMERA_RESOLUTION = (640, 480)
CAMERA_FPS = 30

# Orden de canales del array que entrega la camara:
#   "auto" -> prueba BGR888, cae a RGB888 si falla (recomendado)
#   "bgr"  -> trata el array como BGR directo (sin conversion)
#   "rgb"  -> trata el array como RGB y convierte a BGR
# Si el video se ve azulado prueba: CAMERA_COLOR_MODE=rgb python run.py
# Si se ve rojizo prueba:          CAMERA_COLOR_MODE=bgr python run.py
CAMERA_COLOR_MODE = os.getenv("CAMERA_COLOR_MODE", "auto")

# ====== INFERENCIA ======
INFERENCE_INTERVAL_SEC = int(os.getenv("INFERENCE_INTERVAL_SEC", "30"))
SMOOTHING_WINDOW = 3

# ====== VALIDACION DE PLANTA ======
# Fraccion minima de pixeles vegetales (verde/amarillo/marron) que debe
# tener el frame para pasar al modelo. 0.0 = desactivado.
PLANT_DETECTION_MIN_RATIO = float(os.getenv("PLANT_DETECTION_MIN_RATIO", "0.08"))
PLANT_DETECTION_CENTER_CROP = float(os.getenv("PLANT_DETECTION_CENTER_CROP", "0.5"))

# ====== SENSOR DE TEMPERATURA ======
TEMP_SENSOR_TYPE = os.getenv("TEMP_SENSOR_TYPE", "auto")
DHT22_PIN = 4
TEMP_READ_INTERVAL_SEC = 10

# ====== SERVIDOR ======
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
ALLOW_CORS = True

# ====== MENSAJES POR CLASE ======
MESSAGES = {
    "saludable": {
        "status": "ok",
        "title": "Planta saludable",
        "message": "La planta se ve saludable. Mantén la rutina actual de cuidado.",
        "color": "#22c55e",
    },
    "amarillas": {
        "status": "warning",
        "title": "Hojas amarillas",
        "message": "Posibles causas: exceso de riego, deficiencia de nitrógeno o poca luz. Revisa el sustrato.",
        "color": "#eab308",
    },
    "seca": {
        "status": "alert",
        "title": "Planta seca",
        "message": "Aumenta la frecuencia de riego y verifica que el sustrato no esté compactado.",
        "color": "#ef4444",
    },
    "uncertain": {
        "status": "unknown",
        "title": "Análisis incierto",
        "message": "Se detectó contenido vegetal pero la confianza es baja. Mejora la iluminación y el encuadre.",
        "color": "#94a3b8",
    },
}