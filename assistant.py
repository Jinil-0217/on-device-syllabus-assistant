"""
On-device document QA assistant (Reducate.ai assignment).

Plain idea:
  1. Read a PDF page by page.
  2. Cut each page into small chunks (pieces of text).
  3. For a question, find the 3 chunks whose words match the question
     best. This matching method is called TF-IDF.
  4. Give those chunks to a small language model that runs fully on
     this laptop (Qwen2.5-1.5B, GGUF file, via llama.cpp).
     No internet, no paid API, no cloud model is used for answering.
  5. Print the answer plus the page number and passage it came from,
     so a human can check it.

If the model file is missing, the program falls back to "extractive
mode": it prints the best matching passage itself and clearly labels
it. It never pretends the extractive output came from the model.
"""

import argparse
import re
import sys
import time
from pathlib import Path

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# The exact sentence the model must use when the document has no answer.
# A fixed refusal sentence makes hallucination easy to measure.
REFUSAL = "Not in the document."


def read_pdf_pages(pdf_path):
    """Return a list of (page_number, text). Page numbers start at 1."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        # Collapse the messy spacing that PDF extraction produces.
        text = re.sub(r"\s+", " ", text).strip()
        pages.append((i, text))
    return pages


def make_chunks(pages, chunk_words=180, overlap_words=40):
    """
    Cut each page into chunks of about `chunk_words` words.
    Neighbouring chunks overlap a little so an answer that sits on a
    chunk boundary is not lost. Each chunk remembers its page number.
    """
    chunks = []
    step = max(1, chunk_words - overlap_words)
    for page_number, text in pages:
        words = text.split()
        if not words:
            continue
        for start in range(0, len(words), step):
            piece = words[start:start + chunk_words]
            if len(piece) < 15 and chunks:
                # Tiny tail piece: merge it into the previous chunk.
                chunks[-1]["text"] += " " + " ".join(piece)
                break
            chunks.append({"page": page_number, "text": " ".join(piece)})
            if start + chunk_words >= len(words):
                break
    return chunks


class Retriever:
    """Finds the chunks that best match a question, using TF-IDF."""

    def __init__(self, chunks):
        self.chunks = chunks
        # TF-IDF: rare words count more than common words like "the".
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(
            [c["text"] for c in chunks])

    def search(self, question, top_k=3):
        """Return the top_k chunks with their similarity scores."""
        q_vec = self.vectorizer.transform([question])
        scores = cosine_similarity(q_vec, self.matrix)[0]
        best = scores.argsort()[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in best]


def build_prompt(question, hits):
    """Build the instruction we give the small local model."""
    passages = "\n\n".join(
        f"[Page {chunk['page']}] {chunk['text']}" for chunk, _ in hits)
    return (
        "You answer questions using ONLY the passages below, which come "
        "from a university syllabus document.\n"
        f"If the passages do not contain the answer, reply exactly: "
        f"{REFUSAL}\n"
        "Answer in 1-3 short sentences. Do not add facts that are not "
        "in the passages.\n\n"
        f"Passages:\n{passages}\n\n"
        f"Question: {question}\nAnswer:"
    )


class LocalModel:
    """Wraps llama.cpp so the GGUF model runs fully on this machine."""

    def __init__(self, model_path, n_ctx=2048):
        from llama_cpp import Llama  # imported here: optional dependency
        self.llm = Llama(model_path=str(model_path), n_ctx=n_ctx,
                         n_threads=2, verbose=False)

    def answer(self, prompt):
        # temperature=0 means: always pick the most likely next word.
        # Same question + same passages -> same answer. Good for testing.
        out = self.llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=90, temperature=0.0)
        return out["choices"][0]["message"]["content"].strip()


def answer_question(question, retriever, model=None, top_k=3):
    """
    Full pipeline for one question.
    Returns a dict: answer, mode, citations [(page, passage)], seconds.
    """
    start = time.time()
    hits = retriever.search(question, top_k=top_k)
    citations = [(c["page"], c["text"]) for c, _ in hits]

    if model is not None:
        text = model.answer(build_prompt(question, hits))
        mode = "local-model"
    else:
        # Extractive fallback: show the best passage, honestly labelled.
        best_chunk, best_score = hits[0]
        if best_score < 0.05:
            text = REFUSAL
        else:
            text = best_chunk["text"][:600]
        mode = "extractive-fallback (no model file found)"

    return {"answer": text, "mode": mode, "citations": citations,
            "seconds": time.time() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", default="data/syllabus.pdf",
                        help="PDF to answer questions about")
    parser.add_argument("--model", default="models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
                        help="Path to the local GGUF model file")
    parser.add_argument("--chunk-words", type=int, default=180)
    parser.add_argument("--question", default=None,
                        help="Ask one question and exit")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        sys.exit(f"PDF not found: {pdf_path}\n"
                 "Run:  python fetch_document.py   first.")

    pages = read_pdf_pages(pdf_path)
    chunks = make_chunks(pages, chunk_words=args.chunk_words)
    retriever = Retriever(chunks)
    print(f"Loaded {len(pages)} pages -> {len(chunks)} chunks.")

    model = None
    if Path(args.model).exists():
        print(f"Loading local model {args.model} (fully on-device)...")
        model = LocalModel(args.model)
    else:
        print("Model file not found -> extractive fallback mode.")
        print("Run:  python fetch_model.py   to download the model.")

    questions = [args.question] if args.question else []
    if not questions:
        print("Type a question, or 'quit' to stop.")
        while True:
            q = input("\nQuestion: ").strip()
            if q.lower() in ("quit", "exit", ""):
                break
            questions.append(q)
            result = answer_question(q, retriever, model)
            print_result(result)
        return

    print_result(answer_question(questions[0], retriever, model))


def print_result(result):
    print(f"\nAnswer ({result['mode']}, {result['seconds']:.1f}s):")
    print(result["answer"])
    print("\nSources used:")
    for page, passage in result["citations"]:
        print(f"  [Page {page}] {passage[:220]}...")


if __name__ == "__main__":
    main()
