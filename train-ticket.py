from typing import Optional
import requests

llm_url = "http://127.0.0.1:11434/api/chat"
headers = {"Content-Type": "application/json"}

ticket_prices = {"london": "$799", "paris": "$899", "tokyo": "$1400", "berlin": "$499"}

def get_ticket_price(destination_city: str) -> str:
    print(f"Tool get_ticket_price called for {destination_city}")
    city = destination_city.lower()
    return ticket_prices.get(city, "Unknown")

def call_tool_if_needed(response_text: str) -> Optional[str]:
    if "get_ticket_price(" in response_text:
        # Extract the argument (primitive parser for demonstration)
        try:
            arg_start = response_text.index("get_ticket_price(") + len("get_ticket_price(")
            arg_end = response_text.index(")", arg_start)
            arg = response_text[arg_start:arg_end].strip("'\" ")
            return get_ticket_price(arg)
        except Exception as e:
            print("Failed to extract tool call:", e)
    return None

messages = [
    {
        "role": "system",
        "content": 
        "You are a helpful assistant. When asked about ticket prices, call the get_ticket_price(city) tool. "
        "Example: get_ticket_price(city=\"Tokyo\")"
    },
    {
        "role": "user",
        "content": "How much is a ticket to Tokyo?"
    }
]

payload = {
    "model": "llama3.2",  # replace with your Ollama model
    "messages": messages,
    "stream": False
}

response = requests.post(llm_url, headers=headers, json=payload)
data = response.json()
assistant_msg = data.get("message", {}).get("content")
print("Assistant:", assistant_msg)

# Simulate function calling
tool_result = call_tool_if_needed(assistant_msg)
if tool_result:
    print("Tool result:", tool_result)
    messages.append({"role": "assistant", "content": assistant_msg})
    messages.append({"role": "function", "name": "get_ticket_price", "content": tool_result})

    # Re-query with tool result
    payload["messages"] = messages
    response = requests.post(llm_url, headers=headers, json=payload)
    data = response.json()
    final_msg = data.get("message", {}).get("content")
    print("Final Assistant:", final_msg)
