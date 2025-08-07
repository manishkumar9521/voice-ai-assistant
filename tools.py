from huggingface_hub import InferenceClient
from langchain.tools import tool
import os
from dotenv import load_dotenv
import requests

load_dotenv()
hf_token = os.getenv("HF_TOKEN")

# MODEL_NAME = "meta-llama/Llama-3.1-405B-Instruct"

# llm_client = InferenceClient(
#     provider="fireworks-ai",
#     api_key=hf_token,
# )

from langchain.chat_models import init_chat_model
llm_client = init_chat_model(
    temperature=0.7,
    model="llama3.2",
    model_provider="ollama",
    max_tokens=500
)

@tool
def transcribe_audio(audio_path: str) -> str:
    """Transcribes audio into text using Whisper."""
    API_URL = "https://api-inference.huggingface.co/models/openai/whisper-large-v3"
    headers = {
        "Authorization": f"Bearer {hf_token}",
        "Content-Type": "audio/wav",  # Based on Gradio audio format
    }

    with open(audio_path, "rb") as f:
        data = f.read()
    response = requests.post(API_URL, headers=headers, data=data)

    if response.status_code == 200:
        return response.json().get("text", "No transcription returned.")
    else:
        raise Exception(f"Transcription failed: {response.status_code} - {response.text}")

@tool
def generate_text_response(messages: list) -> str:
    """Generates a response using the LLaMA model with conversation history."""
    # completion = llm_client.chat_completion(
    #     messages=messages,  # Use full conversation history
    #     model=MODEL_NAME,
    #     max_tokens=1000,
    # )
    # return completion.choices[0].message["content"].strip()

    response = llm_client.invoke(messages)
    return response.content or ""

import torch
from datasets import load_dataset
from transformers import pipeline
import soundfile as sf
from datetime import datetime

synthesiser = pipeline("text-to-speech", "microsoft/speecht5_tts", device='cpu')
embeddings_dataset = load_dataset("matthijs/cmu-arctic-xvectors", split="validation", trust_remote_code=True)
speaker_embedding = torch.tensor(embeddings_dataset[7306]["xvector"]).unsqueeze(0)

@tool
def generate_speech_response(message: str) -> str:
    """Generates a response using the Microsoft TTS model."""
    current_datetime = datetime.now()
    full_timestamp = current_datetime.strftime("%Y-%m-%d-%H_%M_%S")
    speech = synthesiser(message, forward_params={"speaker_embeddings": speaker_embedding})
    sf.write(f"llm_audio_output/{full_timestamp}_speech.wav", speech["audio"], samplerate=speech["sampling_rate"])
    return f"llm_audio_output/{full_timestamp}_speech.wav"
