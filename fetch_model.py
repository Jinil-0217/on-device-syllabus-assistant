"""Download the local model: Qwen2.5-1.5B-Instruct, GGUF Q4_K_M.
1.5 billion parameters (under the 4B limit), open weights (Apache-2.0),
about 1 GB. Runs fully on your laptop via llama.cpp. No API key.
Source: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF"""
import urllib.request
from pathlib import Path

URL = ("https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/"
       "resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf")
out = Path("models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
out.parent.mkdir(exist_ok=True)
print(f"Downloading {URL}\n(about 1 GB, one time only)")
urllib.request.urlretrieve(URL, out)
print(f"Saved {out} ({out.stat().st_size/1e9:.2f} GB)")
