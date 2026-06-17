from pyexpat.errors import messages

from dotenv import load_dotenv
from groq import Groq
import os

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# This list os the "memory" - it grows with every turn
conversation_history = [
    {
        "role": "system",
        "content": "You are a helpful AI tutor teaching a beginner about LLMs. Keep answers concise and friendly."
    }
]

print("Chat ready! Type 'quit' to exit.\n")

while True:
    # Get user input
    user_input = input("You: ").strip()

    if user_input.lower() == "quit":
        print("Bye!")
        break

    if not user_input:
        continue

    # Send FULL history everytime - this is how memory works
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=conversation_history,
        temperature=0.7
    )

    assistant_reply = response.choices[0].message.content

    # Token usage is in every response
    usage = response.usage
    print(f"\nAI: {assistant_reply}")
    print(
        f"[Tokens used — prompt: {usage.prompt_tokens} | response: {usage.completion_tokens} | total: {usage.total_tokens}]\n")

    # Add assistant reply to the history too
    conversation_history.append({
        "role": "assistant",
        "content": assistant_reply
    })

    print(f"\nAI: {assistant_reply}")