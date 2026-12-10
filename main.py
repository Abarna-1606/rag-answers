"""Ask questions about the documents in docs/.

  python main.py                      -> interactive mode
  python main.py "What is the fee?"   -> one question
"""
import os
import sys

from rag import Index, answer, load_chunks


def show(question, index, use_llm):
    result = answer(question, index, use_llm)
    print(f"\nQ: {question}")
    print(f"A: {result['answer']}")
    for score, p in result["passages"]:
        print(f"   - source: {p['source']} (chunk {p['chunk']}, score {score:.2f})")
        print(f"     \"{p['text']}\"")


if __name__ == "__main__":
    index = Index(load_chunks("docs"))
    use_llm = bool(os.environ.get("ANTHROPIC_API_KEY"))
    print(f"Loaded {len(index.chunks)} chunks. Mode: {'LLM answer' if use_llm else 'extractive (no API key)'}")
    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]), index, use_llm)
    else:
        while True:
            q = input("\nAsk a question (blank to quit): ").strip()
            if not q:
                break
            show(q, index, use_llm)
