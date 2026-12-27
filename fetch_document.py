"""Download the public syllabus PDF (70 pages) into data/syllabus.pdf.
Source: Osmania University B.E. CSE (AI & Data Science) scheme and
syllabi, AICTE Model Curriculum, hosted publicly by M.J. College.
URL: https://mjcollege.ac.in/documents/ai-ds-syllabus.pdf
We fetch it instead of committing it, so the repo stays small and the
source is clear."""
import urllib.request
from pathlib import Path

URL = "https://mjcollege.ac.in/documents/ai-ds-syllabus.pdf"
out = Path("data/syllabus.pdf")
out.parent.mkdir(exist_ok=True)
print(f"Downloading {URL}")
urllib.request.urlretrieve(URL, out)
print(f"Saved {out} ({out.stat().st_size/1e6:.1f} MB)")
