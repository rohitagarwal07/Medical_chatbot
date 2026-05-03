import os
import re
import sqlite3
import hashlib
import json
from datetime import datetime
from pathlib import Path

from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
import google.generativeai as genai
from pypdf import PdfReader
import chromadb
from chromadb.utils import embedding_functions

# ─── App & Config ─────────────────────────────────────────────────────────────

app = Flask(__name__)
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY not found. Copy .env.example to .env and set GEMINI_API_KEY."
    )
os.environ.setdefault("GOOGLE_API_KEY", API_KEY)
genai.configure(api_key=API_KEY)

masked = API_KEY[:4] + "..." + API_KEY[-4:]
print(f"[RAG] Using Gemini API key: {masked}")

# ─── Constants ────────────────────────────────────────────────────────────────

PDF_PATH          = "book.pdf"
DB_PATH           = "unrelated_questions.db"
CHROMA_PERSIST    = "./chroma_db"          
COLLECTION_NAME   = "anatomy_book"
INDEX_HASH_FILE   = "./chroma_db/.pdf_hash" 
CHUNK_SIZE        = 600                    
CHUNK_OVERLAP     = 100                    
TOP_K             = 5                     
MIN_RELEVANCE     = 0.35                   

# ─── ChromaDB — persistent client with Google embedding function ───────────────

Path(CHROMA_PERSIST).mkdir(parents=True, exist_ok=True)

chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST)

google_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=google_ef,
    metadata={"hnsw:space": "cosine"},
)

# ─── SQLite ────────────────────────────────────────────────────────────────────

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS unrelated_questions (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            question  TEXT    NOT NULL,
            timestamp TEXT    NOT NULL,
            answered  INTEGER NOT NULL DEFAULT 0
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ─── PDF → Smart Chunks ────────────────────────────────────────────────────────

def _pdf_hash(pdf_path: str) -> str:
    """MD5 of the PDF file — used to detect changes."""
    h = hashlib.md5()
    with open(pdf_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _split_into_chunks(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping chunks, trying to break on sentence
    boundaries so chunks are semantically coherent.
    """
    # Normalise whitespace
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        if end >= len(text):
            chunks.append(text[start:].strip())
            break

        boundary = max(
            text.rfind(". ", start + size - 150, end),
            text.rfind("? ", start + size - 150, end),
            text.rfind("! ", start + size - 150, end),
        )
        if boundary != -1:
            end = boundary + 1          

        chunk = text[start:end].strip()
        if len(chunk) > 40:             
            chunks.append(chunk)

        start = end - overlap           
    return chunks


def _extract_pages(pdf_path: str) -> list[dict]:
    """
    Extract every page as {'page': N, 'text': '...', 'chapter': '...'}.
    Detect chapter headings via CHAPTER / CHAPTER patterns.
    """
    reader = PdfReader(pdf_path)
    pages = []
    current_chapter = "Preface"

    chapter_re = re.compile(r"CHAP\s*TER\s+(\d+)\s+([\w\s]+)", re.IGNORECASE)

    for page_num, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        m = chapter_re.search(raw)
        if m:
            current_chapter = f"Chapter {m.group(1).strip()}: {m.group(2).strip()}"

        pages.append({
            "page":    page_num,
            "chapter": current_chapter,
            "text":    raw,
        })
    return pages


def load_book_to_rag(pdf_path: str):
    global collection
    """
    Load the book into ChromaDB only if it hasn't been indexed yet
    (or if the PDF has changed). Uses persistent storage so restart
    doesn't re-embed 1317 pages every time.
    """
    if not os.path.exists(pdf_path):
        print(f"[RAG]   Book not found: {pdf_path}")
        return

    current_hash = _pdf_hash(pdf_path)

    if os.path.exists(INDEX_HASH_FILE):
        with open(INDEX_HASH_FILE) as f:
            saved_hash = f.read().strip()
        if saved_hash == current_hash and collection.count() > 0:
            print(f"[RAG] Index already up-to-date ({collection.count()} chunks). Skipping re-index.")
            return

    print("[RAG]  Indexing book — this takes a few minutes on first run...")
    # Clear stale data
    chroma_client.delete_collection(COLLECTION_NAME)
    
    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=google_ef,
        metadata={"hnsw:space": "cosine"},
    )

    pages = _extract_pages(pdf_path)
    print(f"[RAG]   Extracted {len(pages)} pages.")

    ids, docs, metas = [], [], []
    chunk_idx = 0

    for page_data in pages:
        chunks = _split_into_chunks(page_data["text"])
        for chunk in chunks:
            chunk_id = f"c{chunk_idx:06d}"
            ids.append(chunk_id)
            docs.append(chunk)
            metas.append({
                "page":    page_data["page"],
                "chapter": page_data["chapter"],
                "source":  "book.pdf",
            })
            chunk_idx += 1

            if len(ids) >= 200:
                collection.upsert(ids=ids, documents=docs, metadatas=metas)
                print(f"[RAG]   Indexed {chunk_idx} chunks...", end="\r")
                ids, docs, metas = [], [], []

    if ids:
        collection.upsert(ids=ids, documents=docs, metadatas=metas)

    print(f"\n[RAG]  Indexing complete. Total chunks: {chunk_idx}")

    with open(INDEX_HASH_FILE, "w") as f:
        f.write(current_hash)


load_book_to_rag(PDF_PATH)

# ─── RAG Retrieval ─────────────────────────────────────────────────────────────

def retrieve_context(query: str, top_k: int = TOP_K) -> tuple[str, list[dict], float]:
    """
    Query ChromaDB and return:
      - context_text  : concatenated relevant passages
      - sources       : list of {page, chapter} dicts for citation
      - best_score    : highest cosine similarity (0-1); lower = more relevant
    """
    try:
        results = collection.query(
            query_texts=[query],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        if not results or not results["documents"] or not results["documents"][0]:
            return "", [], 1.0

        docs      = results["documents"][0]
        metas     = results["metadatas"][0]
        distances = results["distances"][0]   

        similarities = [1 - (d / 2) for d in distances]
        best_score   = max(similarities)

        relevant = [
            (doc, meta, sim)
            for doc, meta, sim in zip(docs, metas, similarities)
            if sim >= MIN_RELEVANCE
        ]

        if not relevant:
            return "", [], best_score

        context_text = "\n\n---\n\n".join(
            f"[Page {m['page']} | {m['chapter']}]\n{d}"
            for d, m, _ in relevant
        )
        sources = [
            {"page": m["page"], "chapter": m["chapter"], "score": round(s, 3)}
            for _, m, s in relevant
        ]

        return context_text, sources, best_score

    except Exception as e:
        print(f"[RAG]  Retrieval error: {e}")
        return "", [], 1.0


def is_book_related(best_score: float, context: str) -> bool:
    """
    Two-gate check:
    1. Cosine similarity is above threshold
    2. Retrieved context has enough content
    """
    return best_score >= MIN_RELEVANCE and len(context) > 80

# ─── Gemini Model ──────────────────────────────────────────────────────────────

SYSTEM_INSTRUCTION = """You are a knowledgeable, friendly tutor for the textbook "Anatomy and Physiology 2e".

Rules:
- Answer ONLY using the provided book excerpts. Never use outside knowledge.
- If the excerpts don't contain enough information to answer, say exactly:
  "I'm sorry, I couldn't find information about that in the book."
- Use clear, conversational language — no markdown symbols like * or **.
- Be concise but complete. Use numbered lists or plain bullet points (- ) when listing items.
- Always cite the page number and chapter when relevant, e.g.: (Page 45, Chapter 3).
- Never make up facts, definitions, or page numbers."""

model = genai.GenerativeModel(
    "gemini-2.5-flash",
    system_instruction=SYSTEM_INSTRUCTION,
)

def build_rag_prompt(query: str, context: str) -> str:
    return f"""Use only the book excerpts below to answer the question.

=== BOOK EXCERPTS ===
{context}
=== END EXCERPTS ===

Question: {query}

Answer (cite page numbers where helpful):"""

# ─── DB helpers ────────────────────────────────────────────────────────────────

def log_unrelated(question: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO unrelated_questions (question, timestamp) VALUES (?, ?)",
        (question, datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()

# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()

    if not user_message:
        return jsonify({"reply": "Please send a message.", "book_related": False}), 400

    try:
 
        context, sources, best_score = retrieve_context(user_message)

        # 2. Decide if question is book-related
        if not is_book_related(best_score, context):
            log_unrelated(user_message)
            print(f"[CHAT] UNRELATED (score={best_score:.3f}): {user_message}")
            return jsonify({
                "reply":        "I'm sorry, I couldn't find information about that in the book.",
                "book_related": False,
                "score":        round(best_score, 3),
            })

        prompt   = build_rag_prompt(user_message, context)
        response = model.generate_content(prompt)
        reply    = (response.text or "").strip()

        no_info_phrases = [
            "can't find", "cannot find", "no information", "not mentioned",
            "not covered", "outside the scope", "don't have information",
        ]
        if any(p in reply.lower() for p in no_info_phrases):
            log_unrelated(user_message)
            print(f"[CHAT] NOT-IN-BOOK: {user_message}")
            return jsonify({
                "reply":        "I'm sorry, I couldn't find information about that in the book.",
                "book_related": False,
                "score":        round(best_score, 3),
            })

        print(f"[CHAT] OK (score={best_score:.3f}): {user_message}")
        return jsonify({
            "reply":        reply,
            "book_related": True,
            "sources":      sources,
            "score":        round(best_score, 3),
        })

    except Exception as e:
        print(f"[CHAT] ERROR: {e}")
        return jsonify({"reply": f"Server error: {str(e)}"}), 500


@app.route("/unrelated-questions", methods=["GET"])
def get_unrelated_questions():
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute(
            "SELECT id, question, timestamp, answered FROM unrelated_questions ORDER BY timestamp DESC"
        )
        rows = c.fetchall()
        conn.close()
        questions = [
            {"id": r[0], "question": r[1], "timestamp": r[2], "answered": bool(r[3])}
            for r in rows
        ]
        return jsonify({"questions": questions, "total": len(questions)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/mark-answered/<int:question_id>", methods=["POST"])
def mark_answered(question_id):
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("UPDATE unrelated_questions SET answered = 1 WHERE id = ?", (question_id,))
        conn.commit()
        conn.close()
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/rag-stats", methods=["GET"])
def rag_stats():
    """Debug endpoint — shows RAG health at a glance."""
    try:
        total_chunks = collection.count()
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT COUNT(*), SUM(answered) FROM unrelated_questions")
        total_q, answered_q = c.fetchone()
        conn.close()
        return jsonify({
            "collection":          COLLECTION_NAME,
            "total_chunks":        total_chunks,
            "chunk_size":          CHUNK_SIZE,
            "chunk_overlap":       CHUNK_OVERLAP,
            "top_k":               TOP_K,
            "min_relevance":       MIN_RELEVANCE,
            "embedding_model":     "models/embedding-001",
            "llm":                 "gemini-2.5-flash",
            "unrelated_total":     total_q or 0,
            "unrelated_answered":  int(answered_q or 0),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(port=5000, debug=True)