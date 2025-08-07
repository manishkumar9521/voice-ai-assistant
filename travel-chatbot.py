import os
# Import load_dotenv from python-dotenv to load environment variables
from dotenv import load_dotenv
# Import InferenceClient for interacting with the Hugging Face Inference API
from huggingface_hub import InferenceClient

# --- Load environment variables from .env file ---
# Get the directory where the current script is located
script_dir = os.path.dirname(os.path.abspath(__file__))
# Construct the full path to the .env file, assuming it's in the same directory as the script
dotenv_path = os.path.join(script_dir, '.env')
print(f"Attempting to load .env from: {dotenv_path}") # Debugging print
load_dotenv(dotenv_path=dotenv_path) # Explicitly load from the constructed path

# --- API Client Setup ---
# Define the model name. This is the model that the Inference API will use.
MODEL_NAME = "meta-llama/Llama-3.1-405B-Instruct"

# Initialize the InferenceClient.
# It's crucial to set the 'HF_TOKEN' environment variable with your Hugging Face API token.
try:
    # Attempt to get the API key from environment variables.
    # Now, os.environ will also contain variables loaded from the .env file.
    hf_token = os.environ.get("HF_TOKEN")
    print(f"HF_TOKEN after loading .env: {'[TOKEN_LOADED]' if hf_token else '[NOT_LOADED]'}") # Debugging print
    if not hf_token:
        # If not found in environment, raise an error.
        raise ValueError("HF_TOKEN environment variable not set. Please ensure it's in your .env file or set in your environment.")

    client = InferenceClient(
        provider="fireworks-ai",
        api_key=hf_token,
    )
    print("Hugging Face Inference Client initialized.")
    print(f"Using model: {MODEL_NAME}")

except Exception as e:
    print(f"Error initializing InferenceClient: {e}")
    print("Please ensure your Hugging Face API token is set as an environment variable named 'HF_TOKEN' (e.g., in a .env file).")
    # Exit or handle the error appropriately if the client cannot be initialized
    exit()


# --- Chatbot Logic ---
# Define a system prompt to guide the chatbot's responses.
SYSTEM_PROMPT = "You are a friendly and helpful travel assistant. You provide information about destinations, travel tips, and help plan trips. Always keep your responses short and concise and travel-focused only."

# Function to generate a response using the Hugging Face Inference API.
def generate_response(user_input: str, chat_history: list) -> str:
    """
    Generates a response from the language model using the Hugging Face Inference API.

    Args:
        user_input (str): The current input from the user.
        chat_history (list): A list of previous messages in the conversation,
                              formatted as dictionaries with 'role' and 'content'.

    Returns:
        str: The generated response from the chatbot.
    """
    # Construct the full list of messages for the API call.
    # The API expects a list of dictionaries, each with 'role' and 'content'.
    # The system prompt is included at the beginning.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ] + chat_history + [
        {"role": "user", "content": user_input}
    ]

    try:
        # Make the API call to generate a completion.
        # The 'messages' parameter is crucial for multi-turn conversations.
        # Removed 'max_new_tokens' and 'temperature' as direct arguments.
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
        )

        # Extract the generated message content from the API response.
        if completion.choices and len(completion.choices) > 0 and completion.choices[0].message:
            response_content = completion.choices[0].message.content
        else:
            response_content = "Sorry, I couldn't generate a response."
            print("Warning: API response did not contain expected message content.")

    except Exception as e:
        response_content = f"An error occurred while contacting the API: {e}"
        print(f"API Error: {e}")

    return response_content

# --- Main Chat Loop ---
def main():
    """
    Main function to run the chatbot conversation loop.
    """
    print("Welcome to the Travel Chatbot! Type 'exit' to end the conversation.")
    chat_history = [] # Initialize an empty list to store the conversation history.

    while True:
        user_input = input("You: ")
        if user_input.lower() == 'exit':
            print("Goodbye!")
            break

        # Generate the chatbot's response.
        response = generate_response(user_input, chat_history)
        print(f"Bot: {response}")

        # Update the chat history with both the user's message and the bot's response.
        # This is crucial for the chatbot to maintain context in subsequent turns.
        chat_history.append({"role": "user", "content": user_input})
        chat_history.append({"role": "assistant", "content": response})

# Entry point of the script.
if __name__ == "__main__":
    main()
