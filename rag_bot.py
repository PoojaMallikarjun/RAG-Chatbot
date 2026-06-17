import os
import re
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
import chromadb

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ── 1. Load and chunk document ─────────────────────────────────────────
def chunk_text(text, chunk_size=200, overlap=30):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks, current, current_len = [], [], 0
    for sentence in sentences:
        wc = len(sentence.split())
        if current_len + wc > chunk_size and current:
            chunks.append(" ".join(current))
            overlap_sents, overlap_words = [], 0
            for s in reversed(current):
                overlap_words += len(s.split())
                overlap_sents.insert(0, s)
                if overlap_words >= overlap:
                    break
            current, current_len = overlap_sents, overlap_words
        current.append(sentence)
        current_len += wc
    if current:
        chunks.append(" ".join(current))
    return chunks

with open("knowledge.txt", "r") as f:
    raw_text = f.read()

chunks = chunk_text(raw_text)

# ── 2. Embed + store (only if not already indexed) ────────────────────
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
db = chromadb.PersistentClient(path="./chroma_db")

collection_name = "my_docs"
existing = [c.name for c in db.list_collections()]

if collection_name not in existing:
    print(f"Indexing {len(chunks)} chunks...")
    embeddings = embed_model.encode(chunks).tolist()
    collection = db.create_collection(collection_name)
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )
    print("Index saved to disk.")
else:
    collection = db.get_collection(collection_name)
    print(f"Loaded existing index ({collection.count()} chunks).")

# ── 3. Retrieval function ─────────────────────────────────────────────
def retrieve(question, top_k=3):
    q_vec = embed_model.encode([question]).tolist()
    results = collection.query(query_embeddings=q_vec, n_results=top_k)
    return results["documents"][0]  # list of chunk strings

# ── 4. Answer with memory + sources ──────────────────────────────────
conversation_history = [
    {
        "role": "system",
        "content": (
            "You are a helpful assistant that answers questions strictly from "
            "the provided context. If the answer is not in the context, say "
            "'I don't know based on the provided document.' "
            "Always be concise and cite which part of the context you used."
        )
    }
]

def ask(question):
    # Retrieve relevant chunks
    context_chunks = retrieve(question)
    context = "\n\n---\n\n".join(
        [f"[Chunk {i+1}]: {c}" for i, c in enumerate(context_chunks)]
    )

    # Build user message with context injected
    user_message = f"""Context from document:
{context}

Question: {question}

Answer based only on the context above. Mention which chunk(s) you used."""

    # Add to history and call LLM
    conversation_history.append({"role": "user", "content": user_message})

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=conversation_history,
        temperature=0
    )

    answer = response.choices[0].message.content

    # Store clean answer in history (not the full context prompt)
    conversation_history[-1] = {"role": "user", "content": question}
    conversation_history.append({"role": "assistant", "content": answer})

    return answer, context_chunks

# ── 5. Chat loop ──────────────────────────────────────────────────────
print("\n RAG Chatbot ready. Type 'quit' to exit, 'history' to see memory.\n")

while True:
    question = input("You: ").strip()
    if not question:
        continue
    if question.lower() == "quit":
        print("Bye!")
        break
    if question.lower() == "history":
        print("\n── Conversation so far ──")
        for msg in conversation_history[1:]:  # skip system prompt
            role = "You" if msg["role"] == "user" else "AI"
            print(f"{role}: {msg['content'][:120]}...")
        print()
        continue

    answer, sources = ask(question)
    print(f"\nAI: {answer}")
    print(f"\n   Sources used:")
    for i, s in enumerate(sources):
        print(f"   [{i+1}] {s[:100]}...")
    print()