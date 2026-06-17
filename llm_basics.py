from dotenv import load_dotenv
from groq import Groq
import os

# Load your .env file
load_dotenv()

# Create client — automatically picks up GROQ_API_KEY from .env
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Your first API call
response = client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[
        {"role": "user", "content": "What is a token in an LLM? Explain in 3 sentences."}
    ]
)

print(response.choices[0].message.content)

def ask(prompt, temperature=0.0):
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature
    )
    return response.choices[0].message.content

prompt = "Give me a creative name for an AI startup."

print("=== Temperature 0.0 (deterministic) ===")
print(ask(prompt, temperature=0.0))

print("\n=== Temperature 1.0 (creative) ===")
print(ask(prompt, temperature=1.0))