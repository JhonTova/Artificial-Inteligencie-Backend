# 🌱 Plant Classifier Backend

Backend FastAPI para clasificar plantas en tiempo real usando TFLite + cámara + sensores.

## 📦 Estructura del proyecto

```
plant_backend/
├── app/
│   ├── __init__.py
│   ├── main.py          ← FastAPI app y endpoints
│   ├── config.py        ← Configuración central (EDITA AQUÍ)
│   ├── camera.py        ← Manejo de cámara (CSI/USB/fake)
│   ├── classifier.py    ← Modelo TFLite + inferencia
│   └── sensors.py       ← Sensor de temperatura
├── model/               ← ⚠️ AQUÍ va tu modelo
│   ├── plant_model_fp16.tflite   ← (lo metes tú)
│   └── class_names.txt           ← (lo metes tú)
├── static/              ← (vacío, para tu frontend si quieres)
├── run.py               ← Punto de entrada
├── requirements.txt
└── README.md
```

---

## 🚀 Instalación paso a paso

### 1. Coloca tu modelo

Mete estos 2 archivos en la carpeta `model/`:

- `plant_model_fp16.tflite`
- `class_names.txt`

**Importante:** los nombres de archivo deben coincidir exactamente con los configurados en `app/config.py`. Si tienes otro nombre, edita `MODEL_PATH` ahí.

### 2. Instala dependencias

#### En Raspberry Pi:

```bash
sudo apt update
sudo apt install -y python3-pip python3-opencv libatlas-base-dev libjpeg-dev

# Si vas a usar la Pi Camera CSI:
sudo apt install -y python3-picamera2

# Crea entorno virtual (recomendado)
python3 -m venv venv --system-site-packages   # --system-site-packages para que vea picamera2
source venv/bin/activate

# Instala el resto
pip install -r requirements.txt
```

#### En PC (para pruebas sin cámara/sensores):

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Configura tu hardware (opcional)

Edita `app/config.py` o usa variables de entorno:

```bash
# Forzar modo de cámara
export CAMERA_TYPE=picamera   # o "usb", "fake", "auto"

# Cambiar intervalo de inferencia (segundos)
export INFERENCE_INTERVAL_SEC=30

# Configurar sensor
export TEMP_SENSOR_TYPE=dht22  # o "ds18b20", "cpu", "fake", "auto"
```

### 4. Ejecuta el servidor

```bash
python run.py
```

Verás algo así:

```
==================================================
🌱 Iniciando Plant Classifier Backend
==================================================
[INFO] Cámara iniciada (backend: picamera2)
[INFO] Modelo cargado (tflite_runtime): plant_model_fp16.tflite
[INFO] Clases: ['amarillas', 'saludable', 'seca']
[INFO] Hilo de inferencia iniciado (cada 30s)
[INFO] Sensor de temperatura iniciado (tipo: cpu)
🚀 Servidor listo en http://0.0.0.0:8000
   Docs: http://0.0.0.0:8000/docs
```

### 5. Pruébalo

Desde tu navegador (en la misma red que la Raspberry):

- `http://<IP-RPi>:8000/` → info del sistema
- `http://<IP-RPi>:8000/docs` → Swagger UI interactiva
- `http://<IP-RPi>:8000/video_feed` → ver el stream
- `http://<IP-RPi>:8000/status` → JSON con todo

---

## 📡 Endpoints disponibles

| Método | Endpoint | Descripción |
|--------|----------|-------------|
| GET    | `/` | Info del sistema y rutas disponibles |
| GET    | `/health` | Healthcheck |
| GET    | `/video_feed` | **Stream MJPEG** — usa esto en `<img src="...">` |
| GET    | `/snapshot` | Un solo JPEG del frame actual |
| GET    | `/diagnosis` | Último resultado del modelo |
| GET    | `/temperature` | Última lectura del sensor |
| GET    | `/status` | **Todo combinado (recomendado para frontend)** |
| POST   | `/analyze_now` | Fuerza inferencia inmediata |
| GET    | `/docs` | Swagger UI |

### Ejemplo de respuesta de `/status`

```json
{
  "timestamp": 1736000000.123,
  "timestamp_iso": "2026-01-04T15:33:20",
  "diagnosis": {
    "predicted_class": "seca",
    "raw_class": "seca",
    "confidence": 0.9234,
    "timestamp": 1736000000.0,
    "timestamp_iso": "2026-01-04T15:33:20",
    "latency_ms": 187.3,
    "scores": {
      "amarillas": 0.0521,
      "saludable": 0.0245,
      "seca": 0.9234
    },
    "info": {
      "status": "alert",
      "title": "Planta seca",
      "message": "Aumenta la frecuencia de riego...",
      "color": "#ef4444"
    },
    "inference_count": 12,
    "smoothed": false
  },
  "temperature": {
    "temperature_c": 24.5,
    "humidity_pct": 58.2,
    "source": "dht22",
    "timestamp": 1736000000.0,
    "timestamp_iso": "2026-01-04T15:33:20",
    "available": true
  },
  "camera": {
    "backend": "picamera2",
    "available": true
  },
  "model_loaded": true,
  "next_inference_in_sec": 30
}
```

---

## 🎨 Cómo consumir desde el frontend

```html
<!DOCTYPE html>
<html>
<body>
  <div style="display: flex; gap: 20px;">
    <!-- Video en vivo (se actualiza solo) -->
    <img src="http://<IP-RPi>:8000/video_feed" width="640" height="480" />

    <!-- Estado de la planta -->
    <div id="info">Cargando...</div>
  </div>

  <script>
    const API = "http://<IP-RPi>:8000";
    async function refresh() {
      const r = await fetch(`${API}/status`);
      const data = await r.json();
      document.getElementById("info").innerHTML = `
        <h2 style="color: ${data.diagnosis?.info?.color}">
          ${data.diagnosis?.info?.title || "Sin datos"}
        </h2>
        <p>${data.diagnosis?.info?.message || ""}</p>
        <p>Confianza: ${((data.diagnosis?.confidence || 0) * 100).toFixed(1)}%</p>
        <p>🌡️ Temperatura: ${data.temperature?.temperature_c ?? "N/A"} °C</p>
        ${data.temperature?.humidity_pct ? `<p>💧 Humedad: ${data.temperature.humidity_pct}%</p>` : ""}
      `;
    }
    refresh();
    setInterval(refresh, 5000);  // refresca cada 5 segundos
  </script>
</body>
</html>
```

---

## 🔧 Troubleshooting

| Problema | Solución |
|----------|----------|
| `Modelo no cargado` en logs | Verifica que `plant_model_fp16.tflite` esté en `model/` |
| Cámara no detectada | Edita `CAMERA_TYPE=fake` en `config.py` para probar sin hardware |
| `tflite_runtime` no instala en RPi | Instala con: `pip install tflite-runtime` (Python 3.9-3.11) |
| El video no carga en navegador | Asegúrate de usar `<img src="...">`, NO `<video>` |
| Puerto 8000 ocupado | Cambia `PORT=8080` con variable de entorno |
| CORS bloquea desde frontend externo | Ya está habilitado por defecto (`ALLOW_CORS=True`) |
| Picamera2 no se importa | Crea venv con `--system-site-packages` |

### Modos de prueba (sin hardware)

Para desarrollar el frontend sin la Raspberry conectada:

```bash
# En tu PC, todo en modo simulado:
export CAMERA_TYPE=fake
export TEMP_SENSOR_TYPE=fake
python run.py
```

El servidor arranca y devuelve datos simulados. Útil para probar el frontend desde tu PC.

---

## 🧠 ¿Cómo funciona internamente?

3 hilos corren en paralelo:

1. **Hilo de cámara** → captura frames continuamente (~30 FPS), guarda solo el último.
2. **Hilo de inferencia** → cada 30s toma el último frame, lo pasa al modelo, guarda diagnóstico.
3. **Hilo de sensor** → cada 10s lee temperatura, guarda valor.

Los endpoints HTTP solo *leen* las variables compartidas (rápido, no bloquean). El stream `/video_feed` es un generator que sirve frames JPEG en formato MJPEG, lo cual funciona nativamente en cualquier `<img>` HTML.

---

## ⚙️ Personalización rápida

| Quiero... | Edita en `app/config.py` |
|-----------|--------------------------|
| Cambiar el intervalo de análisis | `INFERENCE_INTERVAL_SEC` |
| Cambiar umbral de confianza | `CONFIDENCE_THRESHOLD` |
| Cambiar mensajes mostrados | `MESSAGES` (dict) |
| Cambiar resolución de cámara | `CAMERA_RESOLUTION` |
| Cambiar suavizado de predicciones | `SMOOTHING_WINDOW` |
| Cambiar puerto/host | `HOST`, `PORT` |
