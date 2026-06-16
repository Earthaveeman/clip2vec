import os
import sys
import requests

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8001")

try:
    resp = requests.get(f"{BASE_URL}/health", timeout=5)
    resp.raise_for_status()
    print("Health:", resp.json())
except requests.exceptions.ConnectionError:
    print(f"Error: Unable to connect to {BASE_URL}. Is the server running?")
    sys.exit(1)
except requests.exceptions.Timeout:
    print(f"Error: Connection to {BASE_URL} timed out.")
    sys.exit(1)
except requests.exceptions.RequestException as e:
    print(f"Error: {e}")
    sys.exit(1)

try:
    with open("demo.jpg", "rb") as f:
        resp = requests.post(f"{BASE_URL}/image2vec", files={"file": f}, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    print("Image embedding dim:", data["dimension"])
    print("Image embedding (first 8 dims):", data["embedding"][:8])
except FileNotFoundError:
    print("Error: demo.jpg not found. Place a demo image in the current directory.")
    sys.exit(1)
except requests.exceptions.RequestException as e:
    print(f"Error calling /image2vec: {e}")
    if e.response is not None:
        print(f"  Server response: {e.response.text}")
    sys.exit(1)

try:
    resp = requests.post(f"{BASE_URL}/text2vec", json={"text": "a cute cat"}, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    print("Text embedding dim:", data["dimension"])
    print("Text embedding (first 8 dims):", data["embedding"][:8])
except requests.exceptions.RequestException as e:
    print(f"Error calling /text2vec: {e}")
    if e.response is not None:
        print(f"  Server response: {e.response.text}")
    sys.exit(1)
