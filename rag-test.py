
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# Load LLaMA model (adjust model name if needed)
model_name = "Qwen/Qwen1.5-0.5B-Chat"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")

llm_pipeline = pipeline("text-generation", model=model, tokenizer=tokenizer)

# Retrieve relevant chunks
query = "who is Avery Lancaster?"
prompt = f"Context:\nI'm doing good!\n\nQuestion: {query}\nAnswer:"

response = llm_pipeline(prompt, max_new_tokens=200)[0]["generated_text"]
print(response)
