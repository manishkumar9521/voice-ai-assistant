import os
from dotenv import load_dotenv
import requests

try:
    load_dotenv()
    API_URL = "https://router.huggingface.co/hf-inference/models/openai/whisper-large-v3-turbo"
    headers = {
        "Authorization": f"Bearer {os.environ['HF_TOKEN']}",
    }

    def query(filename):
        with open(filename, "rb") as f:
            data = f.read()
        response = requests.post(API_URL, headers={"Content-Type": "audio/flac", **headers}, data=data)
        return response.json()

    audio_path = "/tmp/gradio/2a3365f3b253f26420fc861f2a321b9cd1ef9cc81950ec5b85ee27dcb9fa2e90/audio.wav"
    output = query(audio_path)
    print(f"output: {output.get("text", "Transcription failed.")}")

except Exception as e:
    print(f"Error initializing InferenceClient: {e}")
    print("Please ensure your Hugging Face API token is set as an environment variable named 'HF_TOKEN' (e.g., in a .env file).")
    # Exit or handle the error appropriately if the client cannot be initialized
    exit()
