"""
Manejador de cámara con detección automática de backend.
Soporta: picamera2 (CSI), OpenCV (USB) y modo fake (sin hardware).
"""
import time
import threading
import logging
from typing import Optional

import numpy as np

from app import config

logger = logging.getLogger(__name__)


class CameraManager:
    """
    Captura frames en un hilo background y mantiene siempre el más reciente.
    Es thread-safe: cualquier endpoint puede pedir el último frame sin bloqueos largos.
    """

    def __init__(self):
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._backend = None
        self._backend_type = None
        self._usb_fourcc = None  # fourcc real que acepta la cámara

    def start(self):
        self._backend_type = self._init_backend()
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info(f"Cámara iniciada (backend: {self._backend_type})")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        self._release_backend()
        logger.info("Cámara detenida")

    def get_frame(self) -> Optional[np.ndarray]:
        """Devuelve una copia del último frame en formato BGR."""
        with self._lock:
            if self._frame is None:
                return None
            return self._frame.copy()

    def get_backend_type(self) -> str:
        return self._backend_type or "none"

    # ---------- Inicialización por backend ----------

    def _init_backend(self) -> str:
        requested = config.CAMERA_TYPE.lower()

        if requested in ("auto", "picamera"):
            if self._try_picamera():
                return "picamera2"
            if requested == "picamera":
                raise RuntimeError("picamera2 no disponible y se forzó CAMERA_TYPE=picamera")

        if requested in ("auto", "usb"):
            if self._try_usb():
                return "usb"
            if requested == "usb":
                raise RuntimeError("Cámara USB no disponible y se forzó CAMERA_TYPE=usb")

        if requested in ("auto", "fake"):
            self._backend = "fake"
            return "fake"

        raise RuntimeError(f"CAMERA_TYPE desconocido: {requested}")

    def _try_picamera(self) -> bool:
        try:
            from picamera2 import Picamera2
            cam = Picamera2()
            # RGB888 es el formato que pide picamera2, pero el array
            # que entrega capture_array() ya viene en orden BGR.
            # NO se aplica ninguna conversión posterior.
            cfg = cam.create_video_configuration(
                main={"size": config.CAMERA_RESOLUTION, "format": "RGB888"}
            )
            cam.configure(cfg)
            cam.start()
            time.sleep(1)
            self._backend = cam
            return True
        except Exception as e:
            logger.warning(f"picamera2 no disponible: {e}")
            return False

    def _try_usb(self) -> bool:
        try:
            import cv2

            cap = cv2.VideoCapture(config.CAMERA_USB_INDEX, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(config.CAMERA_USB_INDEX)
            if not cap.isOpened():
                cap.release()
                return False

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_RESOLUTION[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_RESOLUTION[1])
            cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)

            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            self._usb_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))

            fourcc_str = "".join([
                chr((self._usb_fourcc >> (8 * i)) & 0xFF) for i in range(4)
            ])
            logger.info(f"Cámara USB fourcc real: {fourcc_str} ({self._usb_fourcc})")

            for _ in range(10):
                cap.read()

            self._backend = cap
            return True
        except Exception as e:
            logger.warning(f"USB camera no disponible: {e}")
            return False

    def _release_backend(self):
        if self._backend_type == "picamera2" and self._backend is not None:
            try:
                self._backend.stop()
            except Exception:
                pass
        elif self._backend_type == "usb" and self._backend is not None:
            self._backend.release()

    # ---------- Loop de captura ----------

    def _capture_loop(self):
        import cv2

        MJPG = cv2.VideoWriter_fourcc(*'MJPG')
        YUYV = cv2.VideoWriter_fourcc(*'YUYV')
        YUY2 = cv2.VideoWriter_fourcc(*'YUY2')
        NV12 = cv2.VideoWriter_fourcc(*'NV12')
        I420 = cv2.VideoWriter_fourcc(*'I420')

        frame_interval = 1.0 / config.CAMERA_FPS
        fake_counter = 0

        while self._running:
            t0 = time.time()
            try:
                if self._backend_type == "picamera2":
                    # capture_array() ya entrega BGR aunque el formato
                    # configurado diga RGB888. No convertir.
                    frame = self._backend.capture_array()

                elif self._backend_type == "usb":
                    ret, raw = self._backend.read()
                    if not ret:
                        time.sleep(0.1)
                        continue

                    fourcc = self._usb_fourcc

                    if fourcc == MJPG:
                        frame = raw
                    elif fourcc in (YUYV, YUY2):
                        frame = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_YUYV)
                    elif fourcc == NV12:
                        frame = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_NV12)
                    elif fourcc == I420:
                        frame = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_I420)
                    else:
                        frame = raw
                        logger.debug(f"fourcc desconocido {fourcc}, usando frame directo")

                else:  # fake
                    frame = self._make_fake_frame(fake_counter)
                    fake_counter += 1

                with self._lock:
                    self._frame = frame

            except Exception as e:
                logger.error(f"Error capturando frame: {e}")
                time.sleep(0.5)
                continue

            elapsed = time.time() - t0
            sleep_time = max(0.0, frame_interval - elapsed)
            time.sleep(sleep_time)

    def _make_fake_frame(self, counter: int) -> np.ndarray:
        import cv2
        w, h = config.CAMERA_RESOLUTION
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :] = (40, 100, 40)
        cx = int(w / 2 + 100 * np.sin(counter * 0.05))
        cy = int(h / 2 + 50 * np.cos(counter * 0.05))
        cv2.circle(frame, (cx, cy), 40, (60, 180, 60), -1)
        cv2.putText(frame, "MODO FAKE - Sin camara", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, time.strftime("%H:%M:%S"), (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        time.sleep(0.03)
        return frame


# Instancia global única
camera_manager = CameraManager()
