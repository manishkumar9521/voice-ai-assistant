import os
from dotenv import load_dotenv

load_dotenv()
hf_token = os.getenv("HF_TOKEN")

import torch
from datasets import load_dataset
from transformers import pipeline
import soundfile as sf

from datetime import datetime
current_datetime = datetime.now()
full_timestamp = current_datetime.strftime("%Y-%m-%d-%H_%M_%S")

synthesiser = pipeline("text-to-speech", "microsoft/speecht5_tts", device='cpu')
embeddings_dataset = load_dataset("matthijs/cmu-arctic-xvectors", split="validation", trust_remote_code=True)
speaker_embedding = torch.tensor(embeddings_dataset[7306]["xvector"]).unsqueeze(0)
speech = synthesiser("Hi to an artificial intelligence engineer on the way to mastery!", forward_params={"speaker_embeddings": speaker_embedding})
sf.write(f"llm_audio_output/{full_timestamp}_speech.wav", speech["audio"], samplerate=speech["sampling_rate"])