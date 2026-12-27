# On-Device Syllabus Assistant

A question-answering assistant that runs **fully on your own laptop**.
No paid API, no cloud model, no internet needed while answering.

Built for the Reducate.ai / Planto.ai AI and Data Science Intern
assignment (December 2026) by Jinil Thakkar, Vadodara.

## What it does

- Reads one public document: the Osmania University B.E. CSE
  (Artificial Intelligence and Data Science) scheme and syllabi,
  based on the AICTE Model Curriculum — **70 pages**.
  Source: https://mjcollege.ac.in/documents/ai-ds-syllabus.pdf
- Finds the passages that match your question (TF-IDF retrieval).
- A small open-source model, **Qwen2.5-1.5B-Instruct** (1.5 billion
  parameters, under the 4B limit, Apache-2.0), running locally via
  llama.cpp, writes the answer using only those passages.
- Every answer shows the **page number and passage** it came from.
- If the document does not contain the answer, it replies exactly:
  `Not in the document.`

## Run it (under 10 minutes)

Needs Python 3.10+ and about 1.2 GB free disk (model + document).

```bash
# 1. Install dependencies (one time)
pip install -r requirements.txt
#    If llama-cpp-python tries to compile from source, use the
#    prebuilt CPU wheel instead:
#    pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

# 2. Download the public document (70-page PDF, ~2 MB)
python fetch_document.py

# 3. Download the local model (~1 GB, one time)
python fetch_model.py

# 4. Ask a question
python assistant.py --question "What is the course code of Deep Learning?"

# Or interactive mode
python assistant.py
```

If the model file is missing, the program still runs in a clearly
labelled **extractive fallback mode** (it shows the best matching
passage instead of a model-written answer). It never hides which
mode produced the output.

## Files

| File | What it is |
|---|---|
| `assistant.py` | The whole assistant: PDF reading, chunking, TF-IDF retrieval, local model, citations |
| `evaluate.py` | Runs the 25-question test in two configs, writes `evaluation.csv` |
| `questions.json` | My 25 test questions (10 easy, 10 hard, 5 not in document) with expected answers |
| `fetch_document.py` | Downloads the public 70-page syllabus PDF |
| `fetch_model.py` | Downloads Qwen2.5-1.5B-Instruct GGUF (Q4_K_M) |

## Evaluation

`python evaluate.py` runs all 25 questions twice. The only change
between the two runs is **chunk size**: 180 words (config A) vs
90 words (config B). Results, including accuracy, average response
time, memory use and hallucination rate, are in the submitted
`evaluation.csv` and summarised in the assignment note. All numbers
are from actually running this code; nothing is estimated.

## Honest limitations

- TF-IDF matches words, not meaning. A question using very different
  words from the document can retrieve the wrong passage.
- A 1.5B model is small. It sometimes misreads tables (the syllabus
  is mostly tables, and PDF extraction flattens them).
- The refusal sentence helps, but hallucination is reduced, not zero.
  That is exactly why every answer carries its source passage.

## AI tools disclosure

AI tools were used to help write and debug this code and documents.
Every part was run and checked, the evaluation numbers come from
real runs of this code, and I can explain each file line by line
