# !pip install -U transformers gradio langchain huggingface_hub

from huggingface_hub import login

import os
from dotenv import load_dotenv

load_dotenv()
hf_token = os.getenv("HF_TOKEN")
login(token=hf_token)

from transformers import pipeline
STT_pipe = pipeline("automatic-speech-recognition", model="openai/whisper-tiny")
# LLM_pipe = pipeline("text-generation", model="meta-llama/Llama-3.1-8B-Instruct")

conversation_history = []
SYSTEM_PROMPT = "You are a friendly and helpful travel assistant. You provide information about destinations, travel tips, and help plan trips. Always keep your responses short and concise and travel-focused only."

# from google.colab import userdata
# hf_token = userdata.get('HF_TOKEN')
# login(hf_token, add_to_git_credential=True)

def gradio_pipeline(audio_path):
    global conversation_history

    if audio_path is None:
        print("[ERROR] audio_path is None")
        return "⚠️ No audio received.", "",

    transcription = transcribe_audio.run({"audio_path": audio_path})
    response = generate_text_response.run({"messages": conversation_history})
    return transcription, response

def reset_conversation_memory():
    conversation_history.clear()
    return "", "", "✅ Memory reset. Start a new conversation."

from langchain.tools import tool
@tool
def transcribe_audio(audio_path: str) -> str:
    """Transcribes audio into text using Whisper."""
    # Step 2: Add user message
    transcription = STT_pipe(audio_path)
    conversation_history.append({"role": "user", "content": transcription['text']})
    print(f"Transcription: {transcription['text']}")
    return transcription['text']

import requests
@tool
def generate_text_response(messages: list) -> str:
    """Generates a response using the LLaMA model with conversation history."""

    url = "http://127.0.0.1:11434/api/chat" # This is already correct
    headers = {"Content-Type": "application/json"}
    payload = {
        "model": "llama3.2",
        "messages": messages,
        "stream": False
    }

    response = requests.post(url, headers=headers, json=payload)
    response.raise_for_status()

    data = response.json()
    response_text = data.get("message", {}).get("content")
    conversation_history.append({"role": "assistant", "content": response_text})
    print(f"LLM response: {response_text}")
    return response_text

import gradio as gr
with gr.Blocks(title="Voice Agent with Context Memory") as demo:
    gr.Markdown("## 🎙️ Voice Agent with Whisper + LLaMA + Memory")
    gr.Markdown("Speak a query and get a response from LLM. Memory is retained across turns.")

    with gr.Row():
        audio_input = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Speak or Upload Audio")
        submit_btn = gr.Button("Submit")
        reset_btn = gr.Button("Reset Memory")

    transcript_box = gr.Textbox(label="Transcription")
    response_box = gr.Textbox(label="LLM Response")
    status_box = gr.Textbox(label="Status", interactive=False)

    submit_btn.click(
        fn=gradio_pipeline,
        inputs=audio_input,
        outputs=[transcript_box, response_box]
    )

    reset_btn.click(
        fn=reset_conversation_memory,
        inputs=[],
        outputs=[transcript_box, response_box, status_box]
    )

demo.launch(debug=True)
