import os
import json
import requests

IP = "http://127.0.0.1"
PORT = 5656
HEADERS = {"Authorization": "Bearer 1f63531631cec2bb0ac31ec12a96b34c"}
URL = f"{IP}:{PORT}"

# connection test.
response = requests.get(URL)
print(f"connection test:", flush=True)
print(f"{'passed' if response.status_code == 200 else 'failed'}\n", flush=True)

# API1: get sample image list.
url = f"{URL}/sample_image_list"
response = requests.post(url, headers=HEADERS)
result = response.json()
print("get sample image list:", flush=True)
print(json.dumps(result), "\n", flush=True)

# API2: upload image.
url = f"{URL}/upload"
filepath = "images/sample_usgs.jpg"
with open(filepath, 'rb') as f:
    files = {'file': f}
    response = requests.post(url, files=files, headers=HEADERS)
    result = response.json()
    print("upload image:", flush=True)
    print(json.dumps(result), flush=True)
    image_path = result["image_path"]

# API3: digitalize geologic map.
url = f"{URL}/digitalize"
data = {"image_path": image_path}
response = requests.post(url, json=data, headers=HEADERS)
result = response.json()
print("digitalize geologic map:", flush=True)
print(json.dumps(result), flush=True)
metadata = result["metadata"]

# API4: get sample question list.
url = f"{URL}/sample_question_list"
data = {"metadata": metadata}
response = requests.post(url, json=data, headers=HEADERS)
result = response.json()
print("get sample question list:", flush=True)
print(json.dumps(result), flush=True)

# API5: Q&A.
url = f"{URL}/qa"
question = "what's the title of this geologic map?"
data = {"image_path": image_path, "question": question, "mode": "peace"}
response = requests.post(url, json=data, headers=HEADERS)
result = response.json()
print("Q&A:", flush=True)
print(json.dumps(result), flush=True)
answer = result["answer"]
