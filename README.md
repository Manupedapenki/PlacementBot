# PlacemntBot — AI Placement Assistant
A Hybrid RAG chatbot designed for the MVGR College of Engineering placement cell.

## What it does
MVGR PlaceBot is a Hybrid RAG chatbot built specifically for the MVGR College of Engineering placement cell. It dynamically retrieves knowledge from pre-loaded documents and live uploads, delivering accurate and seamless assistance for placement activities.

## Features
- Hybrid RAG (pre-loaded + live upload)
- Confidence score badge
- Source chunk preview
- Smart fallback
- Conversation memory
- Eligibility checker
- Session analytics
- Drive notification banners with countdown

## Tech Stack
- LLM: Groq LLaMA 3 (llama3-8b-8192) — free tier
- Embeddings: HuggingFace all-MiniLM-L6-v2 — runs locally, free
- Vector Store: ChromaDB — persisted locally
- Framework: LangChain ConversationalRetrievalChain
- UI: Streamlit
<img width="1891" height="889" alt="Screenshot 2026-03-22 150937" src="https://github.com/user-attachments/assets/689aeadf-37b1-4d38-a2c4-ccb66b11bb5d" />
<img width="1884" height="861" alt="Screenshot 2026-03-22 150955" src="https://github.com/user-attachments/assets/e3ef94f3-edeb-4d54-a740-6f26d591bf08" />
<img width="1891" height="889" alt="Screenshot 2026-03-22 150937" src="https://github.com/user-attachments/assets/ee37fdd5-5bda-45b6-9ed0-0e61b5711ace" />

## Setup Instructions
### 1. Install dependencies
    pip install -r requirements.txt

### 2. Add your Groq API key
Create `.streamlit/secrets.toml` with:
    GROQ_API_KEY = "your_groq_key_here"
    ADMIN_PASSWORD = "your_admin_password"

Get a free Groq key at: console.groq.com

### 3. Run the app
    streamlit run app.py

Then click "Build Knowledge Base" in the sidebar.

## Project Structure
```text
RagBot/
├── app.py                  # Main Streamlit application
├── requirements.txt        # Project dependencies
├── README.md               # Project documentation
├── .gitignore              # Files to ignore in Git
├── docs/                   # Knowledge base
├── chroma_db/              # Local vector database
└── .streamlit/
    └── secrets.toml        # API keys and passwords (do not commit)
```

## Knowledge Base
The `docs/` folder contains the knowledge base. New company drives can be added by uploading `.txt` or `.pdf` files.

## Note
"A Pydantic V1 compatibility warning may appear in terminal with Python 3.14 — this does not affect functionality."

## Built for
Cerevyn Solutions campus drive — MVGR College of Engineering, March 2026.
Problem Statement 6: Dynamic Knowledge Retrieval Chatbot (RAG).
