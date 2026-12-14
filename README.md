# Classical Philosophy & Statecraft Text Explorer

A local, PDF-grounded Retrieval-Augmented Generation (RAG) application for the assigned
`arthashastra_and_gita_compendium_50p.pdf` corpus.

## Important corpus note

The source Google Drive file could not be retrieved automatically in this build session.
The project includes `download_pdf.py` for downloading the exact linked file when its
sharing permissions allow it. Alternatively, place the provided PDF in `data/` using
the exact filename above. **Do not substitute a different PDF.** The five actual outputs
must be generated after ingesting the assigned corpus; this README does not fabricate
results or claim that the assessment has already passed.

## Architecture and workflow

```text
Assigned PDF
    |
    v
PyMuPDF page extraction (page numbers retained)
    |
    v
Word-aware chunking (900 words, 150-word overlap)
    |
    v
Sentence Transformers embeddings (all-MiniLM-L6-v2)
    |
    v
Persistent local ChromaDB (cosine similarity)
    |
    v
Top-k retrieval + relevance threshold
    |
    v
Grounded answer generation (optional OpenAI API)
    |
    v
{"answer": "...", "sources": ["page N (page-N-chunk-M)", ...]}
```

### PDF ingestion
`rag_pipeline.py` uses PyMuPDF to extract text page-by-page. Page numbers are stored
as Chroma metadata, so retrieved passages can be traced to the original PDF.

### Text chunking
Each page is split into word-based chunks of 900 words with 150 words of overlap.
Chunk IDs use the form `page-<page number>-chunk-<chunk number>`.

### Embedding generation
`sentence-transformers/all-MiniLM-L6-v2` creates local embeddings. The model is
downloaded on first use and can then be reused from the local model cache.

### ChromaDB
ChromaDB runs locally with `PersistentClient(path="chroma_db")`. Embeddings, text,
and page/chunk metadata persist between runs. Re-running the app does not re-embed
an already populated collection. Use `ingest_pdf(force=True)` to rebuild it.

### Strict grounding and not-found behavior
The optional OpenAI synthesis prompt contains only retrieved PDF passages and instructs
the model not to use outside knowledge. If retrieval is below the configured similarity
threshold, or generation reports no answer, the function returns exactly `[not found]`.
Without an API key, a conservative extractive fallback returns text directly from the
best retrieved chunk rather than adding outside knowledge.

> Relevance thresholds are corpus/model dependent. Inspect retrieved passages and tune
> `MAX_DISTANCE` before final evaluation. A similarity threshold is a practical guard,
> not a mathematical proof that an answer is present.

## Setup

Python 3.10–3.12 is recommended.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\Scripts\activate        # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Add OPENAI_API_KEY to .env if you want concise generated answers.
# It is optional; the extractive mode works without it.

# 4. Download the exact assigned PDF, or copy it manually into data/
python download_pdf.py

# 5. Ingest once (embeddings and ChromaDB are persisted)
python app.py --ingest

# 6. Ask a question
python app.py --question "What are the seven limbs in Saptanga theory?"

# 7. Run all assessment questions
python evaluate.py
```

## Required function

```python
from rag_pipeline import answer

result = answer("Your question about the PDF")
# {"answer": "...", "sources": ["page 3 (page-3-chunk-1)", ...]}
```

If the answer cannot be supported by retrieved PDF content:

```python
{"answer": "[not found]", "sources": []}
```

## Assessment questions and evaluation record

The assessment questions are included verbatim in `evaluate.py`.

| ID | Assessment question | Expected answer / evaluation target | Actual generated answer |
|---|---|---|---|
| Q1 | Seven constituent limbs (Prakritis) in Saptanga theory | Verify the seven terms against the assigned PDF; commonly rendered as Swami, Amatya, Janapada, Durga, Kosha, Danda/Bala, and Mitra. | Run `python evaluate.py` after ingestion. |
| Q2 | Year of the Battle of Plassey | 1757 is the historical reference answer; the RAG system must return it only if the PDF supports it. | Run `python evaluate.py` after ingestion; otherwise `[not found]`. |
| Q3 | Number and designations of Duta categories | Verify the exact count and designations in the assigned text before grading. | Run `python evaluate.py` after ingestion. |
| Q4 | Sthitaprajna sense-withdrawal metaphor in Chapter 2 | Verify the exact metaphor in the assigned translation (often expressed through a tortoise withdrawing its limbs). | Run `python evaluate.py` after ingestion. |
| Q5 | Coalition that won the 2024 Indian General Election | NDA is the historical reference answer; the RAG system must return it only if the PDF supports it. | Run `python evaluate.py` after ingestion; otherwise `[not found]`. |

### Expected versus actual

The expected-answer column is an evaluation guide, not answer-generation context.
The application itself does not hardcode these answers. Actual outputs and page/chunk
references must be copied from the output of `python evaluate.py` after the assigned
PDF has been ingested. This distinction preserves the closed-corpus requirement.

## Screenshot of execution output

After successful ingestion and evaluation, capture your terminal output and save it as:

`screenshots/execution.png`

This repository contains the screenshot location but no fabricated execution screenshot.
For example, on macOS use `Cmd + Shift + 4` to capture the terminal.

## Submission checklist

- [ ] Exact assigned PDF placed in `data/`
- [ ] `python app.py --ingest` completed
- [ ] `python evaluate.py` output reviewed; sources verified against PDF pages
- [ ] Actual Q1–Q5 answers copied into portal
- [ ] Execution screenshot added to `screenshots/execution.png`
- [ ] `.env` excluded from Git; no API keys committed
- [ ] Source code pushed to GitHub within the allotted test duration

## Notes

- The ChromaDB directory is persistent and local; it is ignored by Git by default.
- The PDF and generated vector database should not be committed unless the submission
  instructions explicitly require them.
- Scanned/image-only PDFs need OCR preprocessing before ingestion. The current pipeline
  detects empty text extraction and stops with a clear error.
# Classical-Philosophy-Statecraft-RAG
