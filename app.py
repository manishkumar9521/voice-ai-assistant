import gradio as gr
from agent_runner import run_voice_assistant, conversation_history

def pipeline(audio_path):
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()
    transcription, response, output_audio_path = run_voice_assistant(audio_bytes)
    return transcription, response, output_audio_path

def reset_memory():
    conversation_history.clear()
    return "", "", "✅ Memory reset. Start a new conversation."


with gr.Blocks(title="Voice Agent with Context Memory") as demo:
    gr.Markdown("## 🎙️ Voice Agent with Whisper + LLaMA + Memory")
    gr.Markdown("Speak a query and get a response from LLM. Memory is retained across turns.")

    with gr.Row():
        audio_input = gr.Audio(sources="microphone", type="filepath", label="Speak here")
        submit_btn = gr.Button("Submit")
        reset_btn = gr.Button("Reset Memory")

    transcript_box = gr.Textbox(label="Transcription")
    response_box = gr.Textbox(label="LLM Response")
    status_box = gr.Textbox(label="Status", interactive=False)

    output_audio_player = gr.Audio(label="Spoken Response", interactive=False, autoplay=True)

    submit_btn.click(
        fn=pipeline,
        inputs=audio_input,
        outputs=[transcript_box, response_box, output_audio_player]
    )

    reset_btn.click(
        fn=reset_memory,
        inputs=[],
        outputs=[transcript_box, response_box, status_box]
    )

demo.launch()
