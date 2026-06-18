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

# --- Rembg 背景去除演示 ---
print("\n--- Background Removal (Rembg) ---")
try:
    with open("demo.jpg", "rb") as f:
        resp = requests.post(f"{BASE_URL}/remove_bg", files={"file": f}, timeout=60)
    if resp.status_code == 503:
        print("Rembg is not enabled on the server (set ENABLE_REMBG=true to enable)")
    else:
        resp.raise_for_status()
        with open("demo_nobg.png", "wb") as out:
            out.write(resp.content)
        print("Background removed, saved to demo_nobg.png")
except FileNotFoundError:
    print("Error: demo.jpg not found.")
except requests.exceptions.RequestException as e:
    print(f"Error calling /remove_bg: {e}")
    if e.response is not None:
        print(f"  Server response: {e.response.text}")

# --- 去背景后向量化演示 ---
print("\n--- Image2vec with remove_bg=true ---")
try:
    with open("demo.jpg", "rb") as f:
        resp = requests.post(
            f"{BASE_URL}/image2vec",
            files={"file": f},
            params={"remove_bg": "true"},
            timeout=60,
        )
    if resp.status_code == 503:
        print("Rembg is not enabled on the server (set ENABLE_REMBG=true to enable)")
    else:
        resp.raise_for_status()
        data = resp.json()
        print("Image embedding (no bg) dim:", data["dimension"])
        print("Image embedding (no bg, first 8 dims):", data["embedding"][:8])
except FileNotFoundError:
    print("Error: demo.jpg not found.")
except requests.exceptions.RequestException as e:
    print(f"Error calling /image2vec?remove_bg=true: {e}")
    if e.response is not None:
        print(f"  Server response: {e.response.text}")

# --- 双模式向量化演示 ---
print("\n--- Image2vec Dual (raw vs no-bg) ---")
try:
    with open("demo.jpg", "rb") as f:
        resp = requests.post(f"{BASE_URL}/image2vec_dual", files={"file": f}, timeout=90)
    if resp.status_code == 503:
        print("Rembg is not enabled on the server (set ENABLE_REMBG=true to enable)")
    else:
        resp.raise_for_status()
        data = resp.json()
        print("Dimension:", data["dimension"])
        print("Similarity (raw vs no-bg):", round(data["similarity"], 4))
        print("Raw embedding (first 8 dims):", data["embedding_raw"][:8])
        print("No-bg embedding (first 8 dims):", data["embedding_nobg"][:8])
except FileNotFoundError:
    print("Error: demo.jpg not found.")
except requests.exceptions.RequestException as e:
    print(f"Error calling /image2vec_dual: {e}")
    if e.response is not None:
        print(f"  Server response: {e.response.text}")
