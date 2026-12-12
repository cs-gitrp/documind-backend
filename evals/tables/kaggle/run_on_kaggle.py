"""Kaggle GPU runner for evals/tables/vision.py (both models need a GPU; the server stays torch-free).

The private Kaggle dataset holds the eval PDFs (public US government documents, see training/corpus.py),
questions.jsonl and vision.py. Outputs land in /kaggle/working/model_outputs; copy them into
evals/tables/model_outputs/ and run `python -m evals.tables.run`.
"""
import glob
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=5.23.0", "accelerate", "docling-core", "pymupdf"],
               check=True)
src = glob.glob("/kaggle/input/**/vision.py", recursive=True)[0].rsplit("/", 1)[0]
subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"], check=True)
subprocess.run([sys.executable, f"{src}/vision.py", "--corpus", src, "--out", "/kaggle/working/model_outputs",
                "--questions", f"{src}/questions.jsonl"], check=True)
