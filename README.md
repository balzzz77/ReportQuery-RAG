# ReportQuery-RAG — Batch A13

Starter working prototype for natural-language question answering over annual corporate report PDFs.

## Features
- Upload one or more PDF reports
- Extract selectable PDF text with PyMuPDF
- Split text into overlapping chunks
- Generate semantic embeddings with Sentence Transformers
- Retrieve relevant passages using cosine similarity
- Generate context-grounded answers using Groq API (optional)
- Display source file names and page numbers
- Retrieval-only preview when no API key is entered

## Windows installation
Python 3.10–3.12 is recommended.

1. Extract this ZIP file.
2. Open the extracted folder.
3. In File Explorer, click the address bar, type `cmd`, and press Enter.
4. Run these commands:

```bash
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The app normally opens at `http://localhost:8501`.

## Use
1. Upload a text-based annual report PDF.
2. Wait until the app says the documents are indexed.
3. Ask a question, for example: "What was the company's total revenue?"
4. Without an API key, the app returns the most relevant report passages.
5. To generate a natural-language answer, paste a Groq API key in the sidebar. Do not share or commit your key.

Default LLM model: `llama-3.3-70b-versatile`. If that model is not available to your Groq account, select an available model in the sidebar.

## Limitations
- Scanned image-only PDFs are not supported (OCR is not included).
- Complex financial tables may not extract accurately.
- Hybrid retrieval, reranking and formal evaluation are future enhancements.
- LLM-generated answers require a valid Groq API key and internet access.

## Project details
Project: ReportQuery-RAG
Batch: A13
Mentor: Mr G. SRIKANTH

Team:
- 23X01A6223 — BHUTHAPALLY BALAJI
- 23X01A6207 — AMIKOLE BHARATH KUMAR
- 23X01A6256 — ELLENDULA DHIRAJ
- 23X01A6245 — DODDANNAGARI VAMSHI REDDY
- 22X01A6247 — DONGA JAYA SATYA KARTHIK
