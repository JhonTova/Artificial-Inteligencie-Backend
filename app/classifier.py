"""
Clasificador de plantas con TensorFlow Lite.
Carga el modelo una vez y hace inferencia con suavizado de predicciones.

MEJORAS v2:
  - Pre-validación HSV antes de inferir: si no hay suficiente contenido vegetal
    (verde o marrón-tierra) en el frame, devuelve "uncertain" sin gastar CPU en
    la inferencia.  Evita falsos positivos cuando no hay ninguna planta en cuadro.
  - Dequantizado más robusto para modelos fp16 / int8.
  - Logging del resultado de la validación para facilitar ajuste de umbrales.
"""
import time
import logging
import threading
from collections import deque
from typing import Optional, Dict, Any, Tuple

import numpy as np

from app import config
from app.camera import camera_manager

logger = logging.getLogger(__name__)

# Importa tflite_runtime (RPi) o tensorflow.lite (PC) automáticamente
try:
    from ai_edge_litert.interpreter import Interpreter
    tflite = type('tflite', (), {'Interpreter': Interpreter})()
    TFLITE_BACKEND = "ai_edge_litert"
except ImportError:
    try:
        import tflite_runtime.interpreter as tflite
        TFLITE_BACKEND = "tflite_runtime"
    except ImportError:
        try:
            import tensorflow.lite as tflite
            TFLITE_BACKEND = "tensorflow"
        except ImportError:
            tflite = None


# ---------------------------------------------------------------------------
# Rangos HSV para detección de contenido vegetal
# Todos los valores en espacio HSV de OpenCV: H[0-179], S[0-255], V[0-255]
# ---------------------------------------------------------------------------
_PLANT_HSV_RANGES = [
    # Verde claro – Verde oscuro (hojas sanas)
    {"lower": np.array([25,  40,  40]), "upper": np.array([85, 255, 255])},
    # Amarillo-verde (hojas en transición / hojas amarillas)
    {"lower": np.array([15,  40,  60]), "upper": np.array([30, 255, 255])},
    # Marrón-tierra / ocre (hojas secas, tierra húmeda)
    {"lower": np.array([5,   30,  30]), "upper": np.array([20, 200, 180])},
]


def _plant_pixel_ratio(
    frame_bgr: np.ndarray,
    center_crop: float = 0.5,
) -> Tuple[float, int]:
    """
    Calcula qué fracción de píxeles del frame corresponde a tonos vegetales.

    Args:
        frame_bgr:    Frame en formato BGR (OpenCV).
        center_crop:  Proporción del centro que se analiza (0.5 = 50% central).
                      Ignorar bordes reduce ruido de fondo.

    Returns:
        (ratio, plant_pixels)  — ratio en [0, 1].
    """
    import cv2

    h, w = frame_bgr.shape[:2]

    # Recorte central
    if 0.0 < center_crop < 1.0:
        y0 = int(h * (1 - center_crop) / 2)
        y1 = int(h * (1 + center_crop) / 2)
        x0 = int(w * (1 - center_crop) / 2)
        x1 = int(w * (1 + center_crop) / 2)
        roi = frame_bgr[y0:y1, x0:x1]
    else:
        roi = frame_bgr

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    total = roi.shape[0] * roi.shape[1]

    mask = np.zeros((roi.shape[0], roi.shape[1]), dtype=np.uint8)
    for r in _PLANT_HSV_RANGES:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, r["lower"], r["upper"]))

    plant_px = int(np.count_nonzero(mask))
    ratio = plant_px / total if total > 0 else 0.0
    return ratio, plant_px


class PlantClassifier:
    """
    Wrapper del modelo TFLite + hilo de inferencia periódica.
    Mantiene siempre el último diagnóstico disponible.
    """

    def __init__(self):
        self._interpreter = None
        self._input_details = None
        self._output_details = None
        self._class_names = []
        self._lock = threading.Lock()
        self._latest: Dict[str, Any] = self._empty_diagnosis()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._history = deque(maxlen=config.SMOOTHING_WINDOW)
        self._inference_count = 0
        self._loaded = False

    def load(self):
        """Carga modelo y etiquetas. Lanza excepción si fallan."""
        if tflite is None:
            raise RuntimeError(
                "No se encontró tflite_runtime ni tensorflow. "
                "Instala con: pip install tflite-runtime"
            )

        if not config.MODEL_PATH.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo en {config.MODEL_PATH}\n"
                f"Coloca tu archivo .tflite ahí y reinicia."
            )

        if not config.LABELS_PATH.exists():
            raise FileNotFoundError(
                f"No se encontró el archivo de etiquetas en {config.LABELS_PATH}"
            )

        with open(config.LABELS_PATH) as f:
            self._class_names = [l.strip() for l in f if l.strip()]

        self._interpreter = tflite.Interpreter(
            model_path=str(config.MODEL_PATH),
            num_threads=4,
        )
        self._interpreter.allocate_tensors()
        self._input_details = self._interpreter.get_input_details()[0]
        self._output_details = self._interpreter.get_output_details()[0]
        self._loaded = True

        logger.info(f"Modelo cargado ({TFLITE_BACKEND}): {config.MODEL_PATH.name}")
        logger.info(f"Clases: {self._class_names}")
        logger.info(f"Input dtype: {self._input_details['dtype'].__name__}")

    def start(self):
        """Arranca el hilo de inferencia periódica."""
        if not self._loaded:
            raise RuntimeError("Modelo no cargado. Llama load() primero.")
        self._running = True
        self._thread = threading.Thread(target=self._inference_loop, daemon=True)
        self._thread.start()
        logger.info(f"Hilo de inferencia iniciado (cada {config.INFERENCE_INTERVAL_SEC}s)")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)

    def get_diagnosis(self) -> Dict[str, Any]:
        """Devuelve el último diagnóstico disponible (thread-safe)."""
        with self._lock:
            return dict(self._latest)

    def get_class_names(self) -> list:
        return list(self._class_names)

    def is_loaded(self) -> bool:
        return self._loaded

    def trigger_inference_now(self) -> Dict[str, Any]:
        """Fuerza una inferencia inmediata (sin esperar el ciclo)."""
        frame = camera_manager.get_frame()
        if frame is None:
            return {"error": "No hay frame disponible de la cámara"}
        result = self._validate_and_infer(frame)
        with self._lock:
            self._latest = result
            self._history.append(result["raw_class"])
        return result

    # ---------- Validación + inferencia ----------

    def _validate_and_infer(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Paso 1: comprueba si el frame tiene suficiente contenido vegetal.
        Paso 2: solo si pasa el umbral, llama al modelo TFLite.
        """
        min_ratio = config.PLANT_DETECTION_MIN_RATIO
        crop = config.PLANT_DETECTION_CENTER_CROP

        if min_ratio > 0.0:
            ratio, plant_px = _plant_pixel_ratio(frame_bgr, center_crop=crop)
            logger.debug(
                f"Validación planta: ratio={ratio:.3f} "
                f"(umbral={min_ratio}) píxeles={plant_px}"
            )

            if ratio < min_ratio:
                logger.info(
                    f"Frame rechazado (ratio={ratio:.3f} < {min_ratio}): "
                    "no se detectó planta en cuadro → uncertain"
                )
                result = self._empty_diagnosis()
                result["plant_ratio"] = round(ratio, 4)
                result["timestamp"] = time.time()
                result["timestamp_iso"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                result["inference_count"] = self._inference_count
                result["rejection_reason"] = "no_plant_detected"
                return result

        result = self._infer(frame_bgr)
        ratio, _ = _plant_pixel_ratio(frame_bgr, center_crop=crop) if min_ratio > 0.0 else (None, None)
        if ratio is not None:
            result["plant_ratio"] = round(ratio, 4)
        return result

    # ---------- Internas ----------

    def _empty_diagnosis(self) -> Dict[str, Any]:
        return {
            "predicted_class": None,
            "raw_class": None,
            "confidence": 0.0,
            "timestamp": None,
            "latency_ms": 0.0,
            "scores": {},
            "info": config.MESSAGES["uncertain"],
            "inference_count": 0,
            "smoothed": False,
            "plant_ratio": 0.0,
            "rejection_reason": None,
        }

    def _preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        """BGR (OpenCV) → RGB → redimensionado → normalizado para MobileNetV2."""
        import cv2
        # IMPORTANTE: el modelo fue entrenado con imágenes RGB
        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, config.IMG_SIZE)
        arr = img_resized.astype(np.float32)

        if self._input_details["dtype"] == np.uint8:
            arr = arr.astype(np.uint8)
        else:
            # MobileNetV2 estándar: escalar a [-1, 1]
            arr = (arr / 127.5) - 1.0
            arr = arr.astype(np.float32)

        return np.expand_dims(arr, axis=0)

    def _infer(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        input_data = self._preprocess(frame_bgr)
        t0 = time.time()
        self._interpreter.set_tensor(self._input_details["index"], input_data)
        self._interpreter.invoke()
        output = self._interpreter.get_tensor(self._output_details["index"])[0]
        latency_ms = (time.time() - t0) * 1000

        # Dequantizar si el output es entero (int8 / uint8)
        if self._output_details["dtype"] in (np.uint8, np.int8):
            scale, zp = self._output_details["quantization"]
            output = (output.astype(np.float32) - zp) * scale
        else:
            output = output.astype(np.float32)

        # Softmax defensivo: si el modelo no lo aplica internamente
        # (algunos modelos exportados omiten la capa softmax final)
        exp_o = np.exp(output - np.max(output))
        probs = exp_o / exp_o.sum()

        idx = int(np.argmax(probs))
        raw_class = self._class_names[idx]
        confidence = float(probs[idx])

        if confidence < config.CONFIDENCE_THRESHOLD:
            display_class = "uncertain"
        else:
            display_class = raw_class

        info = config.MESSAGES.get(display_class, config.MESSAGES["uncertain"])

        self._inference_count += 1

        return {
            "predicted_class": display_class,
            "raw_class": raw_class,
            "confidence": round(confidence, 4),
            "timestamp": time.time(),
            "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "latency_ms": round(latency_ms, 2),
            "scores": {
                self._class_names[i]: round(float(probs[i]), 4)
                for i in range(len(self._class_names))
            },
            "info": info,
            "inference_count": self._inference_count,
            "smoothed": False,
            "rejection_reason": None,
        }

    def _apply_smoothing(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Si las últimas N predicciones coinciden mayoritariamente, usa esa."""
        if len(self._history) < config.SMOOTHING_WINDOW:
            return result
        most_common = max(set(self._history), key=self._history.count)
        if most_common != result["raw_class"]:
            info = config.MESSAGES.get(most_common, config.MESSAGES["uncertain"])
            result = dict(result)
            result["predicted_class"] = most_common
            result["info"] = info
            result["smoothed"] = True
        return result

    def _inference_loop(self):
        """Loop principal: inferencia cada INFERENCE_INTERVAL_SEC segundos."""
        time.sleep(2)  # Primera inferencia rápida al arrancar

        while self._running:
            try:
                frame = camera_manager.get_frame()
                if frame is None:
                    logger.warning("No hay frame disponible, reintentando...")
                    time.sleep(2)
                    continue

                result = self._validate_and_infer(frame)
                self._history.append(result["raw_class"] or "uncertain")

                # Solo suavizar si realmente se ejecutó el modelo
                if result.get("rejection_reason") is None and result["raw_class"] is not None:
                    result = self._apply_smoothing(result)

                with self._lock:
                    self._latest = result

                logger.info(
                    f"Inferencia #{result['inference_count']}: "
                    f"{result['predicted_class']} "
                    f"(conf={result['confidence']:.2%}, "
                    f"plant_ratio={result.get('plant_ratio', '?')}) "
                    f"en {result['latency_ms']:.0f}ms"
                )

            except Exception as e:
                logger.error(f"Error en inferencia: {e}", exc_info=True)

            time.sleep(config.INFERENCE_INTERVAL_SEC)


# Instancia global única
classifier = PlantClassifier()