import requests

url = "http://127.0.0.1:11434/api/chat"
headers = {"Content-Type": "application/json"}

context = """
Avery Lancaster is a data scientist at Laney College who developed a novel technique 
for predicting stock market fluctuations using generative AI and reinforcement learning. 
She has a background in neuroscience and is known for bridging cognitive science with machine learning.
"""

question = "Who is Avery Lancaster and what is she known for?"

messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant. Answer the user's question using only the provided context. If the answer is not in the context, say so."
    },
    {
        "role": "user",
        "content": f"Context:\n{context}\n\nQuestion: {question}"
    }
]

payload = {
    "model": "llama3.2",    # replace with your actual model name
    "messages": messages,
    "stream": False
}

try:
    response = requests.post(url, headers=headers, json=payload)
    response.raise_for_status()

    data = response.json()
    assistant_msg = data.get("message", {}).get("content")
    print("Assistant:", assistant_msg)

except requests.exceptions.RequestException as e:
    print("Request failed:", e)
except ValueError:
    print("Failed to decode JSON:", response.text)
