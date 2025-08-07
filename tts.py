import os
from huggingface_hub import InferenceClient
from playsound import playsound
import tempfile
from dotenv import load_dotenv

load_dotenv()
hf_token = os.getenv("HF_TOKEN")

# Initialize the client
client = InferenceClient(
    provider="replicate",
    api_key=hf_token,
)

# audio is returned as bytes
audio_bytes = client.text_to_speech(
    "The answer to the universe is 42",
    model="suno/bark", # Assuming this is the correct model name on the Hub
)

# Create a temporary file to save the audio
# The 'suffix' is important for the player to recognize the file format
with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as temp_audio_file:
    temp_audio_file.write(audio_bytes)
    audio_path = temp_audio_file.name

print(f"Audio saved to: {audio_path}")

# Play the audio file
try:
    playsound(audio_path)
    print("Playing audio...")
except Exception as e:
    print(f"Error playing audio: {e}")
    print("You may need to install an audio playback library for your OS.")

# The temporary file will not be deleted until the script finishes.
# You can also manually delete it if you want.
os.remove(audio_path)