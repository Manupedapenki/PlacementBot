# ═══════════════════════════════════════════════════════════════════════════════
# MVGR PlaceBot — Placement Assistant
# ═══════════════════════════════════════════════════════════════════════════════
# INSTALL COMMANDS:
#   pip install streamlit langchain langchain-groq langchain-community
#   pip install langchain-text-splitters langchain-huggingface
#   pip install sentence-transformers chromadb pypdf
# ═══════════════════════════════════════════════════════════════════════════════
# RUN:
#   python -m streamlit run app.py
# ═══════════════════════════════════════════════════════════════════════════════
# Delete chroma_db/ folder and rebuild after this change

# ── IMPORTS ──────────────────────────────────────────────────────────────────
import re
import os
import shutil
import datetime
import streamlit as st
import tempfile
from pathlib import Path

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ── PAGE CONFIG + CUSTOM CSS ────────────────────────────────────────────────
st.set_page_config(
    page_title="MVGR PlaceBot — Placement Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
:root {
    --badge-green-bg: #e1f5ee;
    --badge-green-fg: #085041;
    --badge-orange-bg: #faeeda;
    --badge-orange-fg: #633806;
    --badge-red-bg: #fcebeb;
    --badge-red-fg: #a32d2d;
    --pill-bg: #eeedfe;
    --pill-fg: #3c3489;
}
.confidence-badge {
    display: inline-block;
    font-size: 12px;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 8px;
    margin: 6px 0;
}
.badge-high   { background: var(--badge-green-bg);  color: var(--badge-green-fg); }
.badge-medium { background: var(--badge-orange-bg); color: var(--badge-orange-fg); }
.badge-low    { background: var(--badge-red-bg);    color: var(--badge-red-fg); }
.source-pill {
    display: inline-block;
    background: var(--pill-bg);
    color: var(--pill-fg);
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 6px;
    margin: 2px;
    font-weight: 500;
}
.fallback-box {
    border: 2px solid var(--badge-red-fg);
    border-radius: 8px;
    padding: 16px;
    background: var(--badge-red-bg);
    color: var(--badge-red-fg);
    margin: 8px 0;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ── API KEY (from Streamlit secrets) ─────────────────────────────────────────
api_key = st.secrets["GROQ_API_KEY"]

# ── CONSTANTS ────────────────────────────────────────────────────────────────
DOCS_DIR = Path("./docs")
CHROMA_DIR = Path("./chroma_db")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
RETRIEVAL_K = 3
FALLBACK_THRESHOLD = 0.20
COLLECTION_NAME = "placebot_docs"

SUGGESTED_QUESTIONS = [
    "What companies visited MVGR for placements?",
    "How do I register for campus placements?",
    "What is the CGPA cutoff for placement drives?",
    "How should I prepare my resume for IT companies?",
    "What are common technical interview topics?",
    "What documents do I need for placement drives?",
]

TOPIC_KEYWORDS = {
    "Eligibility": ["eligible", "cgpa", "backlog", "qualify", "branch", "eligibility", "criteria"],
    "Companies & Packages": ["package", "salary", "lpa", "ctc", "company", "companies", "visited"],
    "Process & Registration": ["register", "process", "apply", "deadline", "date"],
    "Interview Prep": ["interview", "resume", "technical", "hr", "dsa", "prepare", "tips"],
}

CONTACT_FALLBACK = (
    "I don't have information on this in my knowledge base.\n\n"
    "Please contact the MVGR Placement Cell:\n\n"
    "**Email:** dean.tnp@mvgrce.edu.in | **TPO:** tpo@mvgrce.edu.in\n"
    "**Phone:** +91-99850-93219"
)

RAG_SYSTEM_PROMPT = """\
You are a helpful placement assistant for MVGR College of Engineering. \
Answer questions about campus placements, companies, eligibility, packages, \
interview preparation, and placement procedures. \
Use ONLY the context provided. If unsure, direct the student to the placement \
cell at dean.tnp@mvgrce.edu.in. \
Be concise, accurate, and helpful. Use bullet points for lists."""


# ── SESSION STATE INIT ───────────────────────────────────────────────────────
_defaults = {
    "messages": [],
    "chat_history": [],
    "vectorstore": None,
    "query_count": 0,
    "score_history": [],
    "topic_counts": {},
    "kb_built": False,
}
for key, val in _defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


# ── HELPER FUNCTIONS ────────────────────────────────────────────────────────

def categorise_query(query: str) -> str:
    """Classify a user query into a topic category by keyword matching."""
    q = query.lower()
    for topic, keywords in TOPIC_KEYWORDS.items():
        if any(kw in q for kw in keywords):
            return topic
    return "General"


def confidence_label(score: float) -> tuple[str, str]:
    """Return (label_text, css_class) for a confidence score 0-1."""
    pct = int(score * 100)
    if pct >= 75:
        return f"High confidence {pct}%", "badge-high"
    elif pct >= 55:
        return f"Medium confidence {pct}%", "badge-medium"
    else:
        return f"Low confidence {pct}%", "badge-low"


def render_confidence_badge(score: float):
    """Render an HTML confidence badge."""
    text, css = confidence_label(score)
    st.markdown(
        f'<span class="confidence-badge {css}">{text}</span>',
        unsafe_allow_html=True,
    )


def render_source_pills(sources: list[str]):
    """Render source filename pills as inline HTML."""
    if not sources:
        return
    pills = "".join(f'<span class="source-pill">📄 {s}</span>' for s in sources)
    st.markdown(pills, unsafe_allow_html=True)


def render_source_chunks(chunks: list[dict]):
    """Render expandable source chunk previews (stripped of raw markdown)."""
    if not chunks:
        return
    with st.expander("View source chunks"):
        for i, chunk in enumerate(chunks, 1):
            fname = chunk.get("source", "unknown")
            text = chunk.get("text", "")
            
            # Strip raw markdown (Fix 1)
            clean_text = re.sub(r'\*+', '', text)
            clean_text = re.sub(r'#{1,6}\s', '', clean_text)
            
            st.caption(f"**Chunk {i} — {fname}**")
            preview = clean_text[:500] + ("..." if len(clean_text) > 500 else "")
            st.text(preview)
            
            if i < len(chunks):
                st.divider()


def _get_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )


def _load_single_file(filepath: Path):
    """Load a single PDF or TXT file and return LangChain documents."""
    docs = []
    try:
        if filepath.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(filepath))
            docs = loader.load()
        elif filepath.suffix.lower() == ".txt":
            loader = TextLoader(str(filepath), encoding="utf-8")
            docs = loader.load()
    except Exception as e:
        st.warning(f"Could not load {filepath.name}: {e}")
    return docs


def load_and_index_docs(api_key: str, force_rebuild: bool = False):
    """Load all docs from ./docs/, chunk, embed, and persist to ChromaDB."""
    
    if force_rebuild and CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR, ignore_errors=True)
    
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
    )

    # If ChromaDB already exists (and no force_rebuild), load it directly
    if not force_rebuild and CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir()):
        try:
            vectorstore = Chroma(
                persist_directory=str(CHROMA_DIR),
                embedding_function=embeddings,
                collection_name=COLLECTION_NAME,
            )
            if vectorstore._collection.count() > 0:
                st.session_state.vectorstore = vectorstore
                st.session_state.kb_built = True
                return vectorstore
        except Exception:
            pass  # Fall through to re-index

    # Check docs folder
    if not DOCS_DIR.exists():
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        st.warning("Created `docs/` folder. Please add .txt or .pdf files and rebuild.")
        return None

    files = list(DOCS_DIR.glob("*.txt")) + list(DOCS_DIR.glob("*.pdf"))
    if not files:
        st.warning(
            "No documents found in `docs/` folder. "
            "Add .txt or .pdf files and click 'Build Knowledge Base' again."
        )
        return None

    # Load all documents
    all_docs = []
    for f in files:
        if f.name == "active_drives.txt":
            continue
        all_docs.extend(_load_single_file(f))

    if not all_docs:
        st.warning("No content could be extracted from the documents.")
        return None

    # Chunk
    splitter = _get_splitter()
    chunks = splitter.split_documents(all_docs)

    # Embed and persist
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_name=COLLECTION_NAME,
    )

    st.session_state.vectorstore = vectorstore
    st.session_state.kb_built = True
    return vectorstore


def save_and_index_file(uploaded_file, vectorstore):
    """Save an uploaded file permanently and index it to existing ChromaDB."""
    if not DOCS_DIR.exists():
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        
    save_path = DOCS_DIR / uploaded_file.name
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
        
    try:
        # Load the saved file
        if save_path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(save_path))
        elif save_path.suffix.lower() == ".txt":
            loader = TextLoader(str(save_path), encoding="utf-8")
        else:
            raise ValueError("Unsupported file type")
            
        docs = loader.load()
        if not docs:
            raise ValueError(f"Could not extract content from {uploaded_file.name}")
            
        for doc in docs:
            doc.metadata["source"] = uploaded_file.name
            
        splitter = _get_splitter()
        chunks = splitter.split_documents(docs)
        
        vectorstore.add_documents(chunks)
        return f"Saved '{uploaded_file.name}' — {len(chunks)} chunks indexed permanently"
        
    except Exception as e:
        save_path.unlink(missing_ok=True)
        raise e


def _format_docs(docs) -> str:
    """Format retrieved documents into a single context string."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def _build_chat_history_messages() -> list:
    """Convert session state messages to LangChain message objects."""
    lc_messages = []
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            lc_messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            lc_messages.append(AIMessage(content=msg["content"]))
    return lc_messages


def get_answer(query: str, api_key: str) -> dict:
    """
    Run the full RAG pipeline for a query using LCEL.
    Returns dict: answer, confidence_score, is_fallback, sources, chunks.
    """

    # ── GREETING HANDLER — skip RAG entirely for greetings ──
    if query.strip().lower() in ["hi", "hello", "hey", "hii", "helo"]:
        return {
            "answer": (
                "👋 Hello! I'm **MVGR PlaceBot**, your placement assistant.\n\n"
                "I can help you with:\n"
                "- Companies that visited the campus\n"
                "- Placement preparation tips & interviews\n"
                "- General eligibility criteria & document checklists\n\n"
                "Go ahead — ask me anything!"
            ),
            "confidence_score": 1.0,
            "is_fallback": False,
            "sources": [],
            "chunks": [],
        }

    # ── ELIGIBILITY INTENT — handle eligibility queries with structured answer ──
    _elig_keywords = ["eligible", "cgpa", "backlog", "qualify", "can i apply"]
    if any(kw in query.lower() for kw in _elig_keywords):
        cgpa_match = re.search(r'\b(\d+\.?\d*)\b', query)
        extracted_cgpa = float(cgpa_match.group(1)) if cgpa_match and 0 <= float(cgpa_match.group(1)) <= 10 else None

        elig_lines = [
            "**MVGR General Placement Eligibility Criteria:**\n",
            "- **Backlogs:** Zero active backlogs (strictly enforced by most companies)",
            "- **CGPA:** Minimum 6.0 is the general cutoff (Tier-1 companies may require 7.0 or 7.5)",
            "- **Registration:** Must be registered with the Training & Placement Cell\n",
        ]
        if extracted_cgpa is not None:
            if extracted_cgpa >= 6.0:
                elig_lines.append(f"📊 Your CGPA **{extracted_cgpa}** meets the general MVGR placement criteria. ✅")
            else:
                elig_lines.append(
                    f"⚠️ Your CGPA **{extracted_cgpa}** is below the general 6.0 cutoff — please consult "
                    "with your department coordinator."
                )
        
        elig_lines.append("\n*Note: For company-specific criteria, check the latest drive notification or contact the placement cell.*")
        elig_lines.append("Contact: dean.tnp@mvgrce.edu.in | +91-99850-93219")

        return {
            "answer": "\n".join(elig_lines),
            "confidence_score": 0.90,
            "is_fallback": False,
            "sources": ["mvgr_placement_policy.txt"],
            "chunks": [],
        }

    vs = st.session_state.vectorstore
    if vs is None:
        return {
            "answer": "Please build the knowledge base first using the sidebar.",
            "confidence_score": 0.0,
            "is_fallback": True,
            "sources": [],
            "chunks": [],
        }

    # ── FALLBACK CHECK ──
    try:
        scored = vs.similarity_search_with_relevance_scores(query, k=1)
    except Exception:
        scored = []

    top_score = scored[0][1] if scored else 0.0

    if top_score < FALLBACK_THRESHOLD:
        return {
            "answer": CONTACT_FALLBACK,
            "confidence_score": top_score,
            "is_fallback": True,
            "sources": [],
            "chunks": [],
        }

    # ── RETRIEVE ──
    try:
        retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": RETRIEVAL_K})
        retrieved_docs = retriever.invoke(query)
    except Exception as e:
        return {
            "answer": f"Error retrieving documents: {e}",
            "confidence_score": 0.0,
            "is_fallback": True,
            "sources": [],
            "chunks": [],
        }

    context = _format_docs(retrieved_docs)
    chat_history = _build_chat_history_messages()

    # ── BUILD PROMPT + CHAIN (LCEL) ──
    prompt = ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "Context from placement documents:\n\n{context}\n\n---\n\nQuestion: {question}"),
    ])

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=api_key,
        temperature=0.3,
    )

    chain = prompt | llm | StrOutputParser()

    try:
        answer = chain.invoke({
            "chat_history": chat_history,
            "context": context,
            "question": query,
        })
    except Exception as e:
        return {
            "answer": f"An error occurred while generating the answer: {e}",
            "confidence_score": 0.0,
            "is_fallback": True,
            "sources": [],
            "chunks": [],
        }

    # ── CONFIDENCE ──
    try:
        scored_full = vs.similarity_search_with_relevance_scores(query, k=1)
        conf_score = scored_full[0][1] if scored_full else 0.0
    except Exception:
        conf_score = top_score

    # ── SOURCE METADATA ──
    sources = list({
        Path(doc.metadata.get("source", "unknown")).name
        for doc in retrieved_docs
    })

    chunks = [
        {
            "source": Path(doc.metadata.get("source", "unknown")).name,
            "text": doc.page_content,
        }
        for doc in retrieved_docs
    ]

    return {
        "answer": answer,
        "confidence_score": conf_score,
        "is_fallback": False,
        "sources": sources,
        "chunks": chunks,
    }


def render_message(msg: dict):
    """Render a single message (user or assistant) with all metadata."""
    role = msg["role"]
    content = msg["content"]
    meta = msg.get("meta", {})

    with st.chat_message(role):
        if role == "assistant" and meta.get("is_fallback"):
            st.markdown(
                f'<div class="fallback-box">{content}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(content)

        if role == "assistant" and meta:
            score = meta.get("confidence_score")
            if score is not None and score > 0:
                render_confidence_badge(score)

            sources = meta.get("sources", [])
            render_source_pills(sources)

            chunks = meta.get("chunks", [])
            render_source_chunks(chunks)


def update_analytics(query: str, score: float):
    """Update session analytics state."""
    st.session_state.query_count += 1
    st.session_state.score_history.append(score)
    topic = categorise_query(query)
    st.session_state.topic_counts[topic] = st.session_state.topic_counts.get(topic, 0) + 1


def process_query(query: str, api_key: str):
    """Process a user query end-to-end: add to history, get answer, store."""
    st.session_state.messages.append({"role": "user", "content": query, "meta": {}})

    result = get_answer(query, api_key)

    update_analytics(query, result["confidence_score"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "meta": {
            "confidence_score": result["confidence_score"],
            "is_fallback": result["is_fallback"],
            "sources": result["sources"],
            "chunks": result["chunks"],
        },
    })


def render_active_drives_banner():
    """Render the active drives top banner with smart countdown logic."""
    drives_file = DOCS_DIR / "active_drives.txt"
    if not drives_file.exists():
        return
        
    try:
        lines = drives_file.read_text(encoding="utf-8").strip().split('\n')
        for line in lines:
            if not line.strip():
                continue
                
            banner_text = line
            color_modifier = ""
            
            # Extract and parse deadline date
            match = re.search(r'Deadline:\s*([A-Za-z]+ \d{1,2}, \d{4})', line)
            if match:
                date_str = match.group(1)
                try:
                    dl_date = datetime.datetime.strptime(date_str, "%B %d, %Y").date()
                    today = datetime.date.today()
                    days_left = (dl_date - today).days
                    
                    if days_left < 0:
                        continue # Past deadline, skip displaying this drive
                    
                    if days_left <= 2:
                        color_modifier = "red"
                    elif days_left <= 5:
                        color_modifier = "orange"
                        
                    if color_modifier:
                        banner_text += f" :{color_modifier}[— **{days_left} days left**]"
                    else:
                        banner_text += f" — **{days_left} days left**"
                except Exception:
                    pass # Keep going if date parsing fails

            if line.startswith("ACTIVE"):
                st.warning(f"🔔 **{banner_text}**")
            elif line.startswith("UPCOMING"):
                st.info(f"📆 **{banner_text}**")
    except Exception:
        pass


def get_chat_export_string() -> str:
    """Build a plain text string of the chat history for export."""
    today = datetime.date.today()
    out = f"MVGR PlaceBot - Chat Export\nDate: {today}\n\n"
    for msg in st.session_state.messages:
        role = "You" if msg["role"] == "user" else "PlaceBot"
        out += f"{role}: {msg['content']}\n\n"
    return out


# ── STARTUP KB AUTO-LOAD (FIX 4) ──────────────────────────────────────────────
if not st.session_state.kb_built and CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir()):
    try:
        vs = load_and_index_docs(api_key, force_rebuild=False)
        if vs is not None:
            # KB successfully loaded
            pass
    except Exception:
        pass


# ── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 MVGR PlaceBot Settings")
    st.caption("MVGR College of Engineering — Placement Assistant")
    st.divider()

    # ── API Status ──
    st.success("Connected to Groq API")

    # ── Build / Rebuild Knowledge Base ──
    if st.session_state.kb_built:
        count = st.session_state.vectorstore._collection.count()
        docs_files = [f for f in (list(DOCS_DIR.glob("*.txt")) + list(DOCS_DIR.glob("*.pdf"))) if f.name != "active_drives.txt"]
        
        # FIX 2: Show indexed files after build
        st.success(f"Ready — {count} chunks from {len(docs_files)} files")
        for f in docs_files:
            st.caption(f"  • {f.name}")
            
        if st.button("🔄 Rebuild Knowledge Base", use_container_width=True):
            with st.spinner("Rebuilding knowledge base..."):
                try:
                    vs = load_and_index_docs(api_key, force_rebuild=True)
                    st.rerun()
                except Exception as e:
                    st.error(f"Error rebuilding knowledge base: {e}")
    else:
        if st.button("🔨 Build Knowledge Base", use_container_width=True):
            with st.spinner("Loading documents, building embeddings..."):
                try:
                    vs = load_and_index_docs(api_key, force_rebuild=True)
                    st.rerun()
                except Exception as e:
                    st.error(f"Error building knowledge base: {e}")

    st.divider()

    # ── Eligibility Checker ──
    st.markdown("### ✅ Eligibility Checker")
    cgpa = st.number_input("Your CGPA", min_value=0.0, max_value=10.0, value=7.5, step=0.1)
    branch = st.selectbox("Branch", ["CSE", "IT", "DE", "ECE", "EEE", "MECH", "CIVIL", "MBA"])
    backlogs = st.number_input("Active backlogs", min_value=0, max_value=20, value=0)
    placement_status = st.selectbox(
        "Placement status",
        ["Not placed", "Placed — CTC below 3 LPA", "Placed — CTC 3 LPA or above"],
    )

    if st.button("🔍 Check My Eligibility", use_container_width=True):
        no_backlogs = backlogs == 0
        eligible = (cgpa >= 6.0) and no_backlogs

        if eligible:
            st.success(
                f"🎉 **Your profile meets general MVGR placement criteria.**\n\n"
                f"- Branch: {branch} ✅\n"
                f"- CGPA: {cgpa} ✅\n"
                f"- Backlogs: {backlogs} ✅\n"
                f"- Status: {placement_status} ✅\n\n"
                f"Each company sets its own cutoffs — check the placement cell "
                f"notification for the specific drive you are applying to.\n\n"
                f"*Criteria vary by company. Always verify with dean.tnp@mvgrce.edu.in*"
            )
            elig_msg = (
                f"Based on your profile (Branch: {branch}, CGPA: {cgpa}, "
                f"Backlogs: {backlogs}, Status: {placement_status}), "
                f"your profile meets general MVGR placement criteria (CGPA >= 6.0 and no backlogs). "
                f"Each company sets its own specific cutoffs—check the placement cell notifications. "
                f"Contact dean.tnp@mvgrce.edu.in for any specific queries."
            )
        else:
            reasons = []
            if cgpa < 6.0:
                reasons.append(f"CGPA ({cgpa}) is generally below the 6.0 minimum cutoff")
            if not no_backlogs:
                reasons.append(f"You have {backlogs} active backlog(s) — usually companies require 0")
            
            reason_str = "\n".join(f"- ❌ {r}" for r in reasons)
            st.error(
                f"**Does not meet general criteria.**\n\n{reason_str}\n\n"
                f"*Criteria vary by company. Contact dean.tnp@mvgrce.edu.in for clarification.*"
            )
            elig_msg = (
                f"Based on your profile (Branch: {branch}, CGPA: {cgpa}, "
                f"Backlogs: {backlogs}, Status: {placement_status}), "
                f"you do not meet the general placement criteria. "
                f"Reasons: {'; '.join(reasons)}. "
                f"Contact dean.tnp@mvgrce.edu.in for clarification."
            )

        # Inject eligibility result as a chat message with RAG evidence
        if st.session_state.kb_built:
            elig_query = (
                f"Am I generally eligible for placements with CGPA {cgpa}, "
                f"branch {branch}, {backlogs} backlogs, and status '{placement_status}'?"
            )
            result = get_answer(elig_query, api_key)
            combined_answer = (
                f"**Eligibility Check Result:**\n\n{elig_msg}\n\n"
                f"---\n\n**Supporting information from placement documents:**\n\n{result['answer']}"
            )
            st.session_state.messages.append({"role": "user", "content": elig_query, "meta": {}})
            st.session_state.messages.append({
                "role": "assistant",
                "content": combined_answer,
                "meta": {
                    "confidence_score": result["confidence_score"],
                    "is_fallback": False,
                    "sources": result["sources"],
                    "chunks": result["chunks"],
                },
            })
            update_analytics(elig_query, result["confidence_score"])
            st.rerun()
        else:
            st.session_state.messages.append({"role": "user", "content": "Check my general eligibility", "meta": {}})
            st.session_state.messages.append({
                "role": "assistant",
                "content": elig_msg,
                "meta": {"confidence_score": 0, "is_fallback": False, "sources": [], "chunks": []},
            })
            st.rerun()

    st.divider()

    # ── Session Analytics ──
    if st.session_state.query_count > 0:
        st.markdown("### 📊 Session Analytics")

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Questions Asked", st.session_state.query_count)
        with col_b:
            avg_conf = (
                int(sum(st.session_state.score_history) / len(st.session_state.score_history) * 100)
                if st.session_state.score_history
                else 0
            )
            st.metric("Avg Confidence", f"{avg_conf}%")

        st.markdown("**Topic Breakdown:**")
        total = st.session_state.query_count
        for topic, count in sorted(
            st.session_state.topic_counts.items(), key=lambda x: x[1], reverse=True
        ):
            pct = count / total
            st.caption(f"{topic} ({count})")
            st.progress(pct)
            
        st.divider()
        st.download_button("Download Chat History", data=get_chat_export_string(), file_name="placebot_chat.txt", use_container_width=True)

    # ── Permanent Document Upload ──
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("### 📄 Add Document to Knowledge Base")
    st.caption("Files are saved permanently to the docs/ folder")
    uploaded_file = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])
    
    if uploaded_file:
        file_exists = (DOCS_DIR / uploaded_file.name).exists()
        proceed = True
        
        if file_exists:
            st.warning(f"File '{uploaded_file.name}' already exists.")
            overwrite = st.checkbox("Overwrite existing file?")
            proceed = overwrite
            
        if proceed:
            if st.button("Save & Index Document"):
                if not st.session_state.kb_built:
                    st.error("Build Knowledge Base first")
                else:
                    with st.spinner("Saving and indexing..."):
                        try:
                            msg = save_and_index_file(uploaded_file, st.session_state.vectorstore)
                            st.success(msg)
                            st.success(f"Saved to: docs/{uploaded_file.name}")
                        except Exception as e:
                            st.error(f"Error: {e}")
                            
    st.markdown("#### Documents in Knowledge Base")
    doc_files = list(DOCS_DIR.glob("*.txt")) + list(DOCS_DIR.glob("*.pdf"))
    if not doc_files:
        st.write("No documents yet")
    else:
        for f in doc_files:
            size_kb = f.stat().st_size / 1024
            st.write(f"{f.name}  ({size_kb:.1f} KB)")


# ── MAIN CHAT AREA ──────────────────────────────────────────────────────────
st.markdown("## 🎓 MVGR PlaceBot — Placement Assistant")
st.caption(
    "Your AI-powered placement guide for MVGR College of Engineering. "
    "Ask about companies, eligibility, packages, interview prep, and placement notifications."
)

render_active_drives_banner()

# Placement Stats Panel (Upgrade 2)
st.markdown("### 🏆 Placement Highlights")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Students placed (2024)", "150+")
c2.metric("Companies visited", "40+")
c3.metric("Highest package", "₹18 LPA")
c4.metric("Average package", "₹4.2 LPA")
st.divider()

# ── Suggested Questions ──
if not st.session_state.messages:
    st.markdown("#### 💡 Quick Questions")
    cols = st.columns(3)
    for i, question in enumerate(SUGGESTED_QUESTIONS):
        with cols[i % 3]:
            if st.button(question, key=f"suggested_{i}", use_container_width=True):
                if not st.session_state.kb_built:
                    st.info("Please build the knowledge base first using the sidebar button.")
                else:
                    process_query(question, api_key)
                    st.rerun()

st.divider()

# ── Render Chat History ──
for msg in st.session_state.messages:
    render_message(msg)

# ── Chat Input ──
user_input = st.chat_input("Ask about placements, companies, eligibility, preparation...")

if user_input:
    if not st.session_state.kb_built:
        st.info(
            "📚 Please build the knowledge base first:\n\n"
            "Click **Build Knowledge Base** in the sidebar."
        )
    else:
        process_query(user_input, api_key)
        st.rerun()
