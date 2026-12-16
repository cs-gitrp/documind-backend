"""
Run M3 training on a Kaggle T4 (free GPU), from this machine:

  python -m training.m3_retrieval.kaggle push      upload data + train.py as a private dataset, start the private GPU kernel
  python -m training.m3_retrieval.kaggle status    kernel status
  python -m training.m3_retrieval.kaggle fetch     download the trained model, ONNX export and results.json into model/

Needs the Kaggle CLI (training environment) and a token in ~/.kaggle. Kaggle owner: KAGGLE_USER (default chandan294).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path(os.getenv("KAGGLE_WORK", "G:/chandan/.tools/kaggle"))
USER = os.getenv("KAGGLE_USER", "chandan294")
KAGGLE = os.getenv("KAGGLE_CLI", "G:/chandan/.tools/trainenv/Scripts/kaggle.exe")
DATASET, KERNEL = "documind-m3-data", "documind-m3-train"

RUNNER = '''import glob, os, runpy, shutil, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers>=3.3", "datasets", "onnx", "onnxruntime"], check=True)
# Kaggle's mount path for datasets varies (/kaggle/input/<slug> or deeper): find our files instead of assuming it
src = os.path.dirname(glob.glob("/kaggle/input/**/val_corpus.jsonl", recursive=True)[0])
shutil.copytree(src, "/kaggle/working/data", dirs_exist_ok=True)
sys.argv = ["train.py", "--data", "/kaggle/working/data", "--out", "/kaggle/working/model"]
runpy.run_path("/kaggle/working/data/train.py", run_name="__main__")
shutil.rmtree("/kaggle/working/data")
shutil.rmtree("/kaggle/working/.checkpoints", ignore_errors=True)
'''


def _kaggle(*args: str) -> str:
    return subprocess.run([KAGGLE, *args], capture_output=True, text=True, check=True).stdout


def push() -> None:
    ds = WORK / DATASET
    shutil.rmtree(ds, ignore_errors=True)
    ds.mkdir(parents=True)
    for name in ("train.jsonl", "val.jsonl", "val_corpus.jsonl"):
        shutil.copy(HERE / "data" / name, ds / name)
    shutil.copy(HERE / "train.py", ds / "train.py")
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": DATASET, "id": f"{USER}/{DATASET}", "licenses": [{"name": "other"}]}), encoding="utf-8")
    exists = DATASET in _kaggle("datasets", "list", "--mine", "-s", DATASET)
    if exists:
        print(_kaggle("datasets", "version", "-p", str(ds), "-m", "new data", "-r", "zip", "-q"))
    else:
        print(_kaggle("datasets", "create", "-p", str(ds), "-r", "zip", "-q"))       # private by default

    kd = WORK / KERNEL
    shutil.rmtree(kd, ignore_errors=True)
    kd.mkdir(parents=True)
    (kd / "run_m3.py").write_text(RUNNER.format(dataset=DATASET), encoding="utf-8")
    (kd / "kernel-metadata.json").write_text(json.dumps(
        {"id": f"{USER}/{KERNEL}", "title": KERNEL, "code_file": "run_m3.py", "language": "python",
         "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
         "dataset_sources": [f"{USER}/{DATASET}"], "competition_sources": [], "kernel_sources": []}), encoding="utf-8")
    print(_kaggle("kernels", "push", "-p", str(kd)))


def status() -> None:
    print(_kaggle("kernels", "status", f"{USER}/{KERNEL}"))


def fetch() -> None:
    out = WORK / "out-m3"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    print(_kaggle("kernels", "output", f"{USER}/{KERNEL}", "-p", str(out)))
    model = HERE / "model"
    shutil.rmtree(model, ignore_errors=True)
    shutil.copytree(out / "model", model)
    print((model / "results.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    {"push": push, "status": status, "fetch": fetch}[sys.argv[1] if len(sys.argv) > 1 else "status"]()
