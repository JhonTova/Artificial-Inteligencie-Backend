"""
Script de prueba rápida para verificar que los endpoints funcionan.

Uso:
    python test_endpoints.py
    python test_endpoints.py http://192.168.1.50:8000   # IP de la RPi
"""
import sys
import json
import urllib.request

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"


def get(path):
    url = f"{BASE_URL}{path}"
    print(f"\n→ GET {url}")
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            data = json.loads(r.read().decode())
            print(json.dumps(data, indent=2, ensure_ascii=False))
            return data
    except Exception as e:
        print(f"❌ Error: {e}")
        return None


def post(path):
    url = f"{BASE_URL}{path}"
    print(f"\n→ POST {url}")
    try:
        req = urllib.request.Request(url, method="POST")
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read().decode())
            print(json.dumps(data, indent=2, ensure_ascii=False))
            return data
    except Exception as e:
        print(f"❌ Error: {e}")
        return None


if __name__ == "__main__":
    print(f"🧪 Probando backend en {BASE_URL}")
    print("=" * 60)

    get("/")
    get("/health")
    get("/temperature")
    get("/diagnosis")
    get("/status")
    post("/analyze_now")

    print("\n" + "=" * 60)
    print(f"✅ Pruebas completas")
    print(f"   Video stream:  {BASE_URL}/video_feed")
    print(f"   Snapshot:      {BASE_URL}/snapshot")
    print(f"   Swagger UI:    {BASE_URL}/docs")
