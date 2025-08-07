import os
from dotenv import load_dotenv

load_dotenv()
HF_TOKEN = os.environ['HF_TOKEN']

from huggingface_hub import InferenceClient
client = InferenceClient(model="microsoft/speecht5_tts", token=HF_TOKEN)

tts_audio = client.text_to_speech("Hello, how are you today?")
with open("output.wav", "wb") as f:
    f.write(tts_audio)