"""
Lectura de sensor de temperatura.
Soporta DHT22, DS18B20, temperatura del CPU y modo fake.
"""
import time
import random
import logging
import threading
import subprocess
from typing import Optional, Dict, Any

from app import config

logger = logging.getLogger(__name__)


class TemperatureSensor:
    """
    Lee el sensor en background y mantiene el último valor disponible.
    """

    def __init__(self):
        self._latest: Dict[str, Any] = {
            "temperature_c": None,
            "humidity_pct": None,
            "source": None,
            "timestamp": None,
            "available": False,
        }
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._sensor_type = None
        self._dht_device = None

    def start(self):
        self._sensor_type = self._init_sensor()
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()
        logger.info(f"Sensor de temperatura iniciado (tipo: {self._sensor_type})")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._dht_device:
            try:
                self._dht_device.exit()
            except Exception:
                pass

    def get_reading(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._latest)

    # ---------- Inicialización ----------

    def _init_sensor(self) -> str:
        requested = config.TEMP_SENSOR_TYPE.lower()

        if requested in ("auto", "dht22"):
            if self._try_dht22():
                return "dht22"
            if requested == "dht22":
                logger.warning("DHT22 forzado pero no disponible, usando fake")

        if requested in ("auto", "ds18b20"):
            if self._try_ds18b20():
                return "ds18b20"

        if requested in ("auto", "cpu"):
            # CPU temp casi siempre funciona en RPi
            if self._try_cpu():
                return "cpu"

        return "fake"

    def _try_dht22(self) -> bool:
        try:
            import board
            import adafruit_dht
            pin = getattr(board, f"D{config.DHT22_PIN}")
            self._dht_device = adafruit_dht.DHT22(pin)
            # Test read
            _ = self._dht_device.temperature
            return True
        except Exception as e:
            logger.debug(f"DHT22 no disponible: {e}")
            return False

    def _try_ds18b20(self) -> bool:
        try:
            from pathlib import Path
            base = Path("/sys/bus/w1/devices")
            if not base.exists():
                return False
            devs = list(base.glob("28-*"))
            if not devs:
                return False
            self._ds18b20_path = devs[0] / "w1_slave"
            return self._ds18b20_path.exists()
        except Exception:
            return False

    def _try_cpu(self) -> bool:
        try:
            self._read_cpu_temp()
            return True
        except Exception:
            return False

    # ---------- Lectura ----------

    def _read_dht22(self) -> Dict[str, Optional[float]]:
        try:
            t = self._dht_device.temperature
            h = self._dht_device.humidity
            return {"temperature_c": t, "humidity_pct": h}
        except Exception as e:
            logger.debug(f"Lectura DHT22 falló: {e}")
            return {"temperature_c": None, "humidity_pct": None}

    def _read_ds18b20(self) -> Dict[str, Optional[float]]:
        try:
            with open(self._ds18b20_path) as f:
                lines = f.readlines()
            if "YES" not in lines[0]:
                return {"temperature_c": None, "humidity_pct": None}
            t_str = lines[1].split("t=")[-1].strip()
            return {"temperature_c": float(t_str) / 1000.0, "humidity_pct": None}
        except Exception:
            return {"temperature_c": None, "humidity_pct": None}

    def _read_cpu_temp(self) -> Dict[str, Optional[float]]:
        try:
            with open("/sys/class/thermal/thermal_zone0/temp") as f:
                t = float(f.read().strip()) / 1000.0
            return {"temperature_c": t, "humidity_pct": None}
        except Exception:
            try:
                # Fallback: vcgencmd
                out = subprocess.check_output(["vcgencmd", "measure_temp"]).decode()
                t = float(out.replace("temp=", "").replace("'C\n", ""))
                return {"temperature_c": t, "humidity_pct": None}
            except Exception as e:
                raise RuntimeError(f"No se pudo leer CPU temp: {e}")

    def _read_fake(self) -> Dict[str, Optional[float]]:
        # Simula temperatura entre 18 y 28 °C
        return {
            "temperature_c": round(23.0 + random.uniform(-3, 3), 1),
            "humidity_pct": round(55.0 + random.uniform(-15, 15), 1),
        }

    def _read_loop(self):
        while self._running:
            try:
                if self._sensor_type == "dht22":
                    reading = self._read_dht22()
                elif self._sensor_type == "ds18b20":
                    reading = self._read_ds18b20()
                elif self._sensor_type == "cpu":
                    reading = self._read_cpu_temp()
                else:
                    reading = self._read_fake()

                if reading["temperature_c"] is not None:
                    with self._lock:
                        self._latest = {
                            "temperature_c": round(reading["temperature_c"], 1),
                            "humidity_pct": (
                                round(reading["humidity_pct"], 1)
                                if reading["humidity_pct"] is not None else None
                            ),
                            "source": self._sensor_type,
                            "timestamp": time.time(),
                            "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            "available": True,
                        }
            except Exception as e:
                logger.error(f"Error leyendo sensor: {e}")

            time.sleep(config.TEMP_READ_INTERVAL_SEC)


temperature_sensor = TemperatureSensor()
