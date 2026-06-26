"""
Interactive RAG demo — run with:  python main.py

Options:
  python main.py --reindex     Rebuild the vector index from data/*.txt
  python main.py --question "How many PTO days do new employees get?"
"""

from __future__ import annotations

import argparse
import sys

from config import CHROMA_DIR, DATA_DIR
from rag_pipeline import ask, build_index, get_chroma_collection


def ensure_index(force_reindex: bool = False) -> None:
    """Build the index on first run, or when --reindex is passed."""
    if force_reindex and CHROMA_DIR.exists():
        import shutil

        shutil.rmtree(CHROMA_DIR)
        print("Cleared existing index.\n")

    collection = get_chroma_collection()
    if force_reindex or collection.count() == 0:
        print("Building knowledge base index (steps 1–4)...")
        print(f"  Loading documents from: {DATA_DIR}")
        count = build_index()
        print(f"  Indexed {count} chunks into ChromaDB at: {CHROMA_DIR}\n")
    else:
        print(f"Using existing index ({collection.count()} chunks in ChromaDB).\n")


def demo_questions() -> list[str]:
  return [
      "How many PTO days do new employees get?",
      "What is the AcmeBot X1 and what does it do?",
      "How do I request a product demo?",
  ]


def run_interactive() -> None:
    print("=" * 60)
    print("  Basic RAG Demo — Acme Robotics Knowledge Base")
    print("  Type a question, or 'demo' for sample questions, 'quit' to exit")
    print("=" * 60)

    while True:
        try:
            question = input("\nYour question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            print("Bye!")
            break
        if question.lower() == "demo":
            for q in demo_questions():
                print(f"\n{'─' * 60}")
                print(f"Q: {q}")
                result = ask(q, verbose=True)
                print(f"\nA: {result['answer']}")
            continue

        result = ask(question, verbose=True)
        print(f"\nA: {result['answer']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Basic RAG demo with Ollama + ChromaDB")
    parser.add_argument("--reindex", action="store_true", help="Rebuild the vector index")
    parser.add_argument("--question", "-q", type=str, help="Ask one question and exit")
    args = parser.parse_args()

    try:
        ensure_index(force_reindex=args.reindex)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.question:
        result = ask(args.question, verbose=True)
        print(f"\nA: {result['answer']}")
        return

    run_interactive()


if __name__ == "__main__":
    main()
