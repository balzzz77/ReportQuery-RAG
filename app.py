import os, re, json, hashlib
from dataclasses import dataclass
from typing import List
from pypdf import PdfReader
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

TITLE = "ReportQuery-RAG"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.3-70b-versatile"

st.set_page_config(page_title=TITLE, page_icon="📄", layout="wide")

@dataclass
class Chunk:
    text: str
    source: str
    page: int

@st.cache_resource(show_spinner="Loading semantic embedding model...")
def get_model(name):
    return SentenceTransformer(name)

def extract_pages(files):
    output = []

    for file in files:
        reader = PdfReader(file)

        for page_number, page in enumerate(reader.pages):
            text = page.extract_text() or ""

            text = re.sub(r"\n{3,}", "\n\n", text)
            text = re.sub(r"[ \t]+", " ", text).strip()

            if text:
                output.append({
                    "source": file.name,
                    "page": page_number + 1,
                    "text": text
                })

    return output

def chunk_pages(pages, size=900, overlap=150):
    result = []
    for p in pages:
        start = 0
        while start < len(p["text"]):
            end = min(start + size, len(p["text"]))
            piece = p["text"][start:end].strip()
            if len(piece) >= 40:
                result.append(Chunk(piece, p["source"], p["page"]))
            if end >= len(p["text"]):
                break
            start = max(start + 1, end - overlap)
    return result

def embed_chunks(chunks, model):
    return np.asarray(model.encode([c.text for c in chunks],
        convert_to_numpy=True, normalize_embeddings=True), dtype=np.float32)

def search(query, chunks, matrix, model, k):
    q = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
    scores = matrix @ q
    ids = np.argsort(scores)[::-1][:min(k, len(chunks))]
    return [(chunks[int(i)], float(scores[int(i)])) for i in ids]

def groq_answer(question, retrieved, key, model_name):
    import urllib.request
    context = "\\n\\n".join(
        f"[{c.source}, page {c.page}]\\n{c.text}" for c, score in retrieved
    )
    payload = {
        "model": model_name, "temperature": 0.2,
        "messages": [
            {"role": "system", "content":
             "Answer only from the supplied annual-report excerpts. Do not invent facts or figures. "
             "If the excerpts do not contain the answer, say so. Cite source file and page."},
            {"role": "user", "content": f"CONTEXT:\\n{context}\\n\\nQUESTION: {question}"}
        ]
    }
    req = urllib.request.Request(GROQ_URL, data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as response:
        data = json.loads(response.read().decode())
    return data["choices"][0]["message"]["content"].strip()

st.title("📄 ReportQuery-RAG")
st.caption("Ask questions about annual corporate reports using Retrieval-Augmented Generation.")

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Groq API key (optional)", value=os.getenv("GROQ_API_KEY", ""), type="password")
    llm_model = st.text_input("LLM model", value=GROQ_MODEL)
    embedding_name = st.text_input("Embedding model", value=EMBED_MODEL)
    top_k = st.slider("Retrieved passages", 1, 10, 5)
    chunk_size = st.slider("Chunk size", 400, 1600, 900, 100)
    overlap = st.slider("Chunk overlap", 0, 400, 150, 25)
    if st.button("Clear indexed documents"):
        for key in ["chunks", "vectors", "fingerprint", "messages"]:
            st.session_state.pop(key, None)
        st.rerun()

files = st.file_uploader("Upload annual report PDF files", type=["pdf"], accept_multiple_files=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

if files:
    fingerprint = hashlib.sha256(b"".join(f.getvalue() for f in files)).hexdigest()
    if st.session_state.get("fingerprint") != fingerprint:
        with st.spinner("Extracting PDF text, splitting chunks and creating embeddings..."):
            pages = extract_pages(files)
            chunks = chunk_pages(pages, chunk_size, overlap)
            if not chunks:
                st.error("No selectable text found. Scanned image-only PDFs need OCR, which is not included in this prototype.")
            else:
                try:
                    model = get_model(embedding_name)
                    vectors = embed_chunks(chunks, model)
                    st.session_state.chunks = chunks
                    st.session_state.vectors = vectors
                    st.session_state.fingerprint = fingerprint
                    st.session_state.messages = []
                    st.session_state.page_count = len(pages)
                except Exception as e:
                    st.error(f"Could not build the search index: {e}")
                    st.info("On first run, an internet connection is needed to download the embedding model.")
    if "chunks" in st.session_state:
        a, b, c = st.columns(3)
        a.metric("PDF files", len(files))
        b.metric("Pages with text", st.session_state.page_count)
        c.metric("Text chunks", len(st.session_state.chunks))
        st.success("Documents indexed. Ask a question below.")

if "chunks" in st.session_state:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    question = st.chat_input("Ask something about the uploaded report...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant report passages..."):
                try:
                    model = get_model(embedding_name)
                    results = search(question, st.session_state.chunks, st.session_state.vectors, model, top_k)
                    if api_key.strip():
                        answer = groq_answer(question, results, api_key.strip(), llm_model.strip())
                    else:
                        answer = ("**Retrieval-only preview:** no Groq key is configured, so the app is showing "
                                  "relevant source passages rather than an LLM-generated answer.\\n\\n")
                        for c, score in results[:3]:
                            answer += f"**{c.source}, page {c.page}** (similarity {score:.3f})\\n\\n{c.text[:650]}...\\n\\n"
                        answer += "Enter a Groq API key in the sidebar to enable generated answers."
                    st.markdown(answer)
                    with st.expander("View all retrieved passages"):
                        for c, score in results:
                            st.markdown(f"**{c.source} — page {c.page}** · similarity `{score:.3f}`")
                            st.write(c.text)
                            st.divider()
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    msg = f"Error: {e}"
                    st.error(msg)
                    st.session_state.messages.append({"role": "assistant", "content": msg})

st.divider()
st.caption("Prototype limitations: text-based PDFs only; OCR for scanned PDFs, financial-table extraction, hybrid search and reranking are not included yet.")
