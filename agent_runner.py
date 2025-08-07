from tools import transcribe_audio, generate_text_response, generate_speech_response

conversation_history = []
SYSTEM_PROMPT = "You are a friendly and helpful travel assistant. You provide information about destinations, travel tips, and help plan trips. Always keep your responses very short and concise and travel-focused only."

def run_voice_assistant(audio_bytes: bytes):
    global conversation_history

    # Save audio to temp
    temp_path = "/tmp/audio.wav"
    with open(temp_path, "wb") as f:
        f.write(audio_bytes)

    # Step 1: Transcribe
    transcription = transcribe_audio.run({"audio_path": temp_path})

    # Step 2: Add user message
    conversation_history.append({"role": "user", "content": transcription})

    # Step 4: Generate response
    response = generate_text_response.run({"messages": conversation_history})

    # Step 5: Store assistant reply
    conversation_history.append({"role": "assistant", "content": response})

    # Step 6: Generate audio using TTS model
    audio_path = generate_speech_response({"message": response})

    return transcription, response, audio_path
