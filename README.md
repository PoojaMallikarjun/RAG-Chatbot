# RAG Document Chatbot

A retrieval-augmented generation (RAG) chatbot that answers questions strictly from your own documents. Built with Python, ChromaDB, Sentence Transformers, and Groq's LLM API.

---

## What it does

- Ingests any plain text document and indexes it into a local vector database
- Retrieves the most semantically relevant chunks for each user question
- Answers questions grounded in your document — refuses to hallucinate outside it
- Cites the source chunks used to generate each answer
- Maintains conversation memory across multiple turns
- Persists the vector index to disk — no re-embedding on restart

---

## Tech stack

| Component | Technology |
|---|---|
| LLM | Llama 3.1 8B via Groq API |
| Embedding model | `all-MiniLM-L6-v2` (Sentence Transformers) |
| Vector database | ChromaDB (persistent, local) |
| Chunking | Sentence-aware with overlap |
| Language | Python 3.9+ |

---

## Project structure

```
rag-chatbot/
├── rag_bot.py        # main application
├── knowledge.txt     # your source document (add your own content)
├── .env              # API keys (never commit this)
├── .gitignore
├── requirements.txt
└── chroma_db/        # auto-created on first run — persisted vector index
```

---

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/yourusername/rag-chatbot.git
cd rag-chatbot
pip install -r requirements.txt
```

### 2. Add your API key

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_api_key_here
```

Get a free Groq API key at [console.groq.com](https://console.groq.com)

### 3. Add your document

Replace the contents of `knowledge.txt` with any text you want the bot to answer questions about — a company wiki, product documentation, research notes, or any plain text content.

### 4. Run

```bash
python rag_bot.py
```

The first run indexes your document and saves it to disk. Every subsequent run loads the index instantly.

---

## Usage

```
RAG Chatbot ready. Type 'quit' to exit, 'history' to see memory.

You: What does this document cover?
AI: Based on [Chunk 1], the document covers...

    Sources used:
    [1] The document covers retrieval-augmented generation...
    [2] RAG systems combine a retrieval step with...

You: Tell me more about the first topic
AI: [remembers previous context and continues...]

You: history
── Conversation so far ──
You: What does this document cover?
AI: Based on [Chunk 1]...

You: quit
```

### Special commands

| Command | Action |
|---|---|
| `quit` | Exit the chatbot |
| `history` | Print the full conversation so far |

---

## How it works

### Indexing phase (runs once)

```
Document → Sentence-aware chunker → Embedding model → ChromaDB (disk)
```

1. The document is split into overlapping chunks of ~200 words at sentence boundaries
2. Each chunk is converted to a 384-dimensional vector using `all-MiniLM-L6-v2`
3. Vectors are stored in a persistent ChromaDB collection

### Query phase (every message)

```
User question → Embed → Vector search → Top 3 chunks → LLM prompt → Answer + sources
```

1. The user's question is embedded using the same model
2. ChromaDB returns the 3 most semantically similar chunks
3. Chunks are injected into the LLM prompt with strict instructions to answer only from context
4. The answer and source citations are returned to the user

### Memory

Conversation history is maintained in memory across turns. The context is injected fresh at retrieval time but stored as clean question/answer pairs in history — preventing token count explosion over long conversations.

---

## Configuration

You can tune these values at the top of `rag_bot.py`:

| Parameter | Default | Effect |
|---|---|---|
| `chunk_size` | 200 words | Larger = more context per chunk, lower precision |
| `overlap` | 30 words | Higher = fewer ideas split across chunk boundaries |
| `top_k` | 3 chunks | More chunks = more context, higher token cost |
| `temperature` | 0 | Higher = more creative answers, more hallucination risk |
| `model` | `llama-3.1-8b-instant` | Swap for any Groq-supported model |

---

## Limitations

- Answers are limited to content in `knowledge.txt` — by design
- ChromaDB is single-machine only; migrate to Pinecone for production scale
- Embedding model max input is ~180 words — chunks longer than this are silently truncated
- Conversation history lives in memory and resets on restart

---

## Extending this project

Ideas for making this production-ready:

- **Multiple documents** — loop over a folder of `.txt` or `.pdf` files and index all of them
- **PDF support** — add `pip install pypdf` and extract text before chunking
- **Better embeddings** — swap `all-MiniLM-L6-v2` for OpenAI `text-embedding-3-small` for higher accuracy
- **Cloud vector DB** — replace ChromaDB with Pinecone for scalable, persistent cloud storage
- **Web UI** — wrap `ask()` in a FastAPI endpoint and add a Streamlit or Gradio frontend
- **Evaluation** — add a test set of question/answer pairs and measure retrieval accuracy

---

## Requirements

```
groq
sentence-transformers
chromadb
python-dotenv
transformers
```

Install all at once:

```bash
pip install groq sentence-transformers chromadb python-dotenv transformers
```

---

## License

MIT — free to use, modify, and build on.

---

## Author

Built as part of a hands-on Agentic AI and LLM learning path.