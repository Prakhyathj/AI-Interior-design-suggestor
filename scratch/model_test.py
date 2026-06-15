import os
import requests
from dotenv import load_dotenv

load_dotenv()
hf_token = os.getenv("HF_TOKEN")

models_to_test = [
    "meta-llama/Llama-3.3-70B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.2-1B-Instruct"
]

prompt = "Hello, what is your name?"

for model in models_to_test:
    api_url = "https://router.huggingface.co/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {hf_token}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 50
    }
    try:
        response = requests.post(api_url, headers=headers, json=payload, timeout=10)
        print(f"{model}: {response.status_code}")
        if response.status_code == 200:
            print("  Success!")
            break
    except Exception as e:
        print(f"{model}: Error {e}")
