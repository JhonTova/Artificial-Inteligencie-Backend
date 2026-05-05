"""
API REST para el clasificador de plantas.

Endpoints:
  GET  /                  → info del sistema
  GET  /video_feed        → stream MJPEG en vivo (para <img> en HTML)
  GET  /snapshot          → JPEG de un solo frame
  GET  /diagnosis         → último diagnóstico del modelo (JSON)
  GET  /temperature       → última lectura del sensor (JSON)
  GET  /status            → todo combinado: diagnosis + temperature + camera
  POST /analyze_now       → fuerza análisis inmediato (sin esperar el ciclo)
  GET  /health            → healthcheck simple
  GET  /docs              → Swagger UI (auto-generado por FastAPI)
"""
import time
import asyncio
import logging
from contextlib import asynccontextmanager

import cv2
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, Response, JSONResponse

from app import config
from app.camera import camera_manager
from app.classifier import classifier, TFLITE_BACKEND
from app.sensors import temperature_sensor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Inicialización y cierre limpio de cámara, modelo y sensor."""
    logger.info("=" * 50)
    logger.info("🌱 Iniciando Plant Classifier Backend")
    logger.info("=" * 50)

    # Cámara
    try:
        camera_manager.start()
    except Exception as e:
        logger.error(f"No se pudo iniciar la cámara: {e}")

    # Modelo
    try:
        classifier.load()
        classifier.start()
    except FileNotFoundError as e:
        logger.error(f"⚠️  MODELO NO CARGADO: {e}")
        logger.error("⚠️  El servidor arranca igual, pero /diagnosis devolverá vacío.")
        logger.error("⚠️  Coloca tu modelo en model/ y reinicia.")
    except Exception as e:
        logger.error(f"Error cargando modelo: {e}", exc_info=True)

    # Sensor
    try:
        temperature_sensor.start()
    except Exception as e:
        logger.error(f"No se pudo iniciar sensor: {e}")

    logger.info(f"🚀 Servidor listo en http://{config.HOST}:{config.PORT}")
    logger.info(f"   Docs: http://{config.HOST}:{config.PORT}/docs")

    yield

    logger.info("🛑 Cerrando servicios...")
    classifier.stop()
    camera_manager.stop()
    temperature_sensor.stop()


app = FastAPI(
    title="Plant Classifier Backend",
    description="Clasifica plantas en saludable / amarillas / seca usando TFLite + cámara",
    version="1.0.0",
    lifespan=lifespan,
)

if config.ALLOW_CORS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


# ===================== ENDPOINTS =====================

@app.get("/")
def root():
    return {
        "service": "Plant Classifier Backend",
        "version": "1.0.0",
        "model_loaded": classifier.is_loaded(),
        "tflite_backend": TFLITE_BACKEND,
        "camera_backend": camera_manager.get_backend_type(),
        "inference_interval_sec": config.INFERENCE_INTERVAL_SEC,
        "endpoints": {
            "video_feed":  "/video_feed",
            "snapshot":    "/snapshot",
            "diagnosis":   "/diagnosis",
            "temperature": "/temperature",
            "status":      "/status",
            "analyze_now": "POST /analyze_now",
            "docs":        "/docs",
        },
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "camera": camera_manager.get_frame() is not None,
        "model": classifier.is_loaded(),
        "uptime": time.time(),
    }


def _mjpeg_generator():
    """
    Generador que produce frames JPEG en formato multipart.
    Cada navegador conectado a /video_feed recibe este flujo continuo.
    """
    boundary = b"--frame"
    while True:
        frame = camera_manager.get_frame()
        if frame is None:
            time.sleep(0.1)
            continue

        # Codifica frame BGR como JPEG
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            continue

        chunk = (
            boundary + b"\r\n"
            b"Content-Type: image/jpeg\r\n"
            b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
            + jpeg.tobytes() + b"\r\n"
        )
        yield chunk

        # Limita FPS del stream para no saturar (~25 FPS)
        time.sleep(0.04)


@app.get("/video_feed")
def video_feed():
    """Stream MJPEG. Úsalo directamente en un <img src='/video_feed'>."""
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/snapshot")
def snapshot():
    """Devuelve un solo JPEG con el frame actual."""
    frame = camera_manager.get_frame()
    if frame is None:
        raise HTTPException(503, "Cámara no disponible aún")
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(500, "Error codificando JPEG")
    return Response(content=jpeg.tobytes(), media_type="image/jpeg")


@app.get("/diagnosis")
def diagnosis():
    """Último resultado del modelo. Se actualiza cada INFERENCE_INTERVAL_SEC."""
    if not classifier.is_loaded():
        return JSONResponse(
            {"error": "Modelo no cargado. Coloca tu .tflite en model/ y reinicia."},
            status_code=503,
        )
    return classifier.get_diagnosis()


@app.get("/temperature")
def temperature():
    """Última lectura del sensor."""
    return temperature_sensor.get_reading()


@app.get("/status")
def status():
    """
    Endpoint todo-en-uno. Recomendado para tu frontend:
    una sola llamada cada N segundos te da diagnosis + temperatura + meta.
    """
    diag = classifier.get_diagnosis() if classifier.is_loaded() else None
    temp = temperature_sensor.get_reading()
    return {
        "timestamp": time.time(),
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "diagnosis": diag,
        "temperature": temp,
        "camera": {
            "backend": camera_manager.get_backend_type(),
            "available": camera_manager.get_frame() is not None,
        },
        "model_loaded": classifier.is_loaded(),
        "next_inference_in_sec": config.INFERENCE_INTERVAL_SEC,
    }


@app.post("/analyze_now")
def analyze_now():
    """Fuerza una inferencia inmediata sin esperar el ciclo."""
    if not classifier.is_loaded():
        raise HTTPException(503, "Modelo no cargado")
    result = classifier.trigger_inference_now()
    return result
