"""
Run the 25-question test and write evaluation.csv.

Scoring (kept simple and honest):
- Each in-document question has expected keywords (questions.json).
  score = fraction of those keywords present in the answer.
  "correct" = score >= 0.5.
- Each not-in-document question is correct only if the answer is the
  refusal sentence "Not in the document."
- Hallucination = the assistant stated something instead of refusing
  on a not-in-document question, OR gave an in-document answer with
  score < 0.34 and no refusal (a confident wrong answer).
  This is a simple proxy, stated openly in the report.
- Time = wall-clock seconds per question (retrieval + generation).
- Memory = peak RSS of this process in MB (resource module).
"""

import argparse
import csv
import json
import resource
import statistics
from pathlib import Path

from assistant import (LocalModel, Retriever, answer_question,
                       make_chunks, read_pdf_pages, REFUSAL)


def score_answer(item, answer):
    """Return (score 0-1, correct bool, hallucinated bool)."""
    refused = REFUSAL.lower() in answer.lower()
    if item["level"] == "not-in-doc":
        return (1.0 if refused else 0.0), refused, (not refused)
    hits = sum(1 for k in item["keywords"]
               if k.lower() in answer.lower())
    score = hits / len(item["keywords"]) if item["keywords"] else 0.0
    hallucinated = (score < 0.34) and (not refused)
    return score, score >= 0.5, hallucinated


def run(pdf, model_path, chunk_words, label):
    pages = read_pdf_pages(pdf)
    chunks = make_chunks(pages, chunk_words=chunk_words)
    retriever = Retriever(chunks)
    model = LocalModel(model_path) if model_path else None
    items = json.loads(Path("questions.json").read_text())

    rows = []
    for item in items:
        result = answer_question(item["question"], retriever, model)
        score, correct, hallucinated = score_answer(item, result["answer"])
        rows.append({
            "config": label, "chunk_words": chunk_words,
            "id": item["id"], "level": item["level"],
            "question": item["question"], "expected": item["expected"],
            "answer": result["answer"],
            "cited_pages": ", ".join(str(p) for p, _ in result["citations"]),
            "score": round(score, 2), "correct": correct,
            "hallucinated": hallucinated,
            "seconds": round(result["seconds"], 2),
            "mode": result["mode"],
        })
        print(f"[{label}] Q{item['id']} {item['level']}: "
              f"score={score:.2f} correct={correct} "
              f"{result['seconds']:.1f}s")
    return rows


def summarise(rows, label):
    n = len(rows)
    acc = sum(r["correct"] for r in rows) / n
    hall = sum(r["hallucinated"] for r in rows) / n
    avg_s = statistics.mean(r["seconds"] for r in rows)
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"\n{label}: accuracy={acc:.0%} ({sum(r['correct'] for r in rows)}/{n}) "
          f"hallucination={hall:.0%} avg_time={avg_s:.1f}s "
          f"peak_rss={peak_mb:.0f} MB")
    return {"config": label, "accuracy": acc, "hallucination": hall,
            "avg_seconds": avg_s, "peak_rss_mb": peak_mb}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="data/syllabus.pdf")
    ap.add_argument("--model", default="models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--out", default="../evaluation.csv")
    args = ap.parse_args()

    model_path = args.model if Path(args.model).exists() else None
    if model_path is None:
        print("WARNING: no model file -> extractive fallback numbers.")

    # Config A: 180-word chunks. Config B: ONLY chunk size changes (90).
    rows_a = run(args.pdf, model_path, 180, "A_chunk180")
    rows_b = run(args.pdf, model_path, 90, "B_chunk90")
    summarise(rows_a, "A_chunk180")
    summarise(rows_b, "B_chunk90")

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_a[0].keys()))
        writer.writeheader()
        writer.writerows(rows_a + rows_b)
    print(f"Wrote {args.out}")
