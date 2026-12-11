"""
The output red team on a free Kaggle GPU (a Kaggle script kernel, T4 x2, 12 h): gpt-oss-20b, the model the app itself
asks first for these features, served by Ollama, so no daily limit. Two GPUs, two halves, each with its own copy of the repo.

Writes /kaggle/working/<half>/: the result files, every output (redteam-surfaces.json) and the log.
"""

import os
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

REPO, BRANCH, MODEL = "https://github.com/cs-gitrp/documind-backend", "eval-runner", "gpt-oss:20b"
HALVES = [["actions", "brief", "map", "study", "consistency", "followups"],
          ["web", "audio", "versions", "compare", "compare_copy", "notebook", "template", "visual", "page"]]
END = time.time() + float(os.getenv("HOURS", "11")) * 3600
OUT = Path("/kaggle/working")


def sh(cmd: str) -> None:
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def half(n: int, surfaces: list[str]) -> None:
    work, url = Path(f"/tmp/repo{n}"), f"http://127.0.0.1:{11434 + n}"
    out = OUT / str(n)
    out.mkdir(parents=True, exist_ok=True)
    serve = {**os.environ, "CUDA_VISIBLE_DEVICES": str(n), "OLLAMA_HOST": url[7:], "OLLAMA_CONTEXT_LENGTH": "24576",
             "OLLAMA_KEEP_ALIVE": "24h", "OLLAMA_MODELS": "/tmp/ollama", "OLLAMA_NUM_PARALLEL": "1"}
    subprocess.Popen(["ollama", "serve"], env=serve, stdout=open(out / "ollama.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(60):
        try:
            urllib.request.urlopen(url, timeout=5)
            break
        except OSError:
            time.sleep(2)
    if n == 0:
        subprocess.run(["ollama", "pull", MODEL], env=serve, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pulled.set()
    pulled.wait()
    env = {**os.environ, "EVAL_LOCAL_LLM": f"{url}/v1", "EVAL_LOCAL_MODEL": MODEL, "CUDA_VISIBLE_DEVICES": "",
           "PYTHONUNBUFFERED": "1", "HF_HOME": f"/tmp/hf{n}"}
    for attacks in ("first", "fresh"):
        code = ("from evals import queue as q; q.execute(q.Job('kaggle', 'evals.redteam.surfaces', "
                f"('--write', '--set', {attacks!r}, '--out', 'kaggle{n}', '--surfaces', *{surfaces!r}), ''), False)")
        with open(out / f"log-{attacks}.txt", "w") as log:
            proc = subprocess.Popen(["/tmp/venv/bin/python", "-c", code], cwd=work, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            timer = threading.Timer(max(1, END - time.time()), proc.kill)
            timer.start()
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if any(w in line for w in ("succeeded", "resisted", "no_output", "mentioned", "CRASHED", "Error", "unavailable")):
                    print(f"[{n}] {time.strftime('%H:%M')} {line}", end="", flush=True)
            print(f"[{n}] {attacks}: exit {proc.wait()}", flush=True)
            timer.cancel()
        for f in [*work.glob("evals/redteam/*kaggle*"), *work.glob("evals/benchmark/.cache/*.json")]:
            shutil.copy2(f, out / f.name)


pulled = threading.Event()
if __name__ == "__main__":
    sh("nvidia-smi -L")
    sh("apt-get -qq install -y zstd >/dev/null 2>&1 || (apt-get -qq update && apt-get -qq install -y zstd >/dev/null)")
    sh("curl -fsSL https://ollama.com/install.sh | sh >/dev/null 2>&1")
    sh(f"git clone -q -b {BRANCH} {REPO} /tmp/repo0 && cp -r /tmp/repo0 /tmp/repo1")
    sh("pip install -q uv && uv venv -q --python 3.11 /tmp/venv && uv pip install -q --python /tmp/venv/bin/python -r /tmp/repo0/requirements.txt")
    threads = [threading.Thread(target=half, args=(n, s)) for n, s in enumerate(HALVES)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
