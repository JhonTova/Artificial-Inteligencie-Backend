"""
Punto de entrada del servidor.

Uso:
    python run.py

Variables de entorno opcionales:
    HOST, PORT, CAMERA_TYPE, CAMERA_USB_INDEX,
    INFERENCE_INTERVAL_SEC, TEMP_SENSOR_TYPE
"""
import uvicorn
from app import config

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=config.HOST,
        port=config.PORT,
        log_level="info",
        reload=False,  # En producción NUNCA uses reload=True con cámara
    )
