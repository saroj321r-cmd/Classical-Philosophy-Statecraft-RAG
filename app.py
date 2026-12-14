"""Command-line interface for the Classical Philosophy & Statecraft RAG explorer."""
import argparse
from rag_pipeline import answer, ingest_pdf

def main():
    parser = argparse.ArgumentParser(description="PDF-grounded Classical Philosophy & Statecraft RAG")
    parser.add_argument("--ingest", action="store_true", help="Ingest the configured PDF into persistent ChromaDB")
    parser.add_argument("--question", "-q", help="Ask a question")
    args = parser.parse_args()

    if args.ingest:
        result = ingest_pdf()
        print(f"Ingestion complete: {result['chunks']} chunks from {result['pages']} pages.")
    if args.question:
        result = answer(args.question)
        print(json_dumps(result))
    if not args.ingest and not args.question:
        parser.print_help()

def json_dumps(value):
    import json
    return json.dumps(value, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
