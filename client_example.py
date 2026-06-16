import requests

BASE_URL = "http://127.0.0.1:8001"

resp = requests.get(f"{BASE_URL}/health")
print("Health:", resp.json())

with open("demo.jpg", "rb") as f:
    resp = requests.post(f"{BASE_URL}/image2vec", files={"file": f})
data = resp.json()
print("Dimension:", data["dimension"])
print("Embedding (first 8 dims):", data["embedding"][:8])

resp = requests.post(f"{BASE_URL}/text2vec", json={"text": "a cute cat"})
data = resp.json()
print("Text embedding dim:", data["dimension"])
