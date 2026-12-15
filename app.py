"""
Hugging Face Space entry point (free tier, CPU-only work).

Free accounts can only host Gradio Spaces on ZeroGPU hardware, and ZeroGPU refuses
to start without one @spaces.GPU function wired to a Gradio event. DocuMind never
needs a GPU (embeddings and reranking run on ONNX Runtime on the CPU), so:

* the whole FastAPI backend (main.app: REST API, chat streaming, MCP at /mcp) is the
  host app, served by uvicorn on the port Spaces expects;
* a small Gradio page is mounted at "/" so visitors to the Space see something useful;
* `_zerogpu_placeholder` is the required GPU function, attached to a hidden button
  that is never clicked, so no GPU quota is ever used.

`import spaces` must come first: on ZeroGPU it patches gr.mount_gradio_app to add the
middleware that reports startup to the ZeroGPU scheduler. Off Spaces it is a no-op,
so `python app.py` also works locally.
"""

import logging
import os
import subprocess
import sys
from pathlib import Path

# Make our INFO logs (persistence, demo documents, warm-up) visible in the Space's log.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _ensure_mcp2() -> None:
    """
    Spaces install gradio[mcp], which pins the MCP SDK below 2.0, while our server is
    written for MCP 2.x. Install our pinned 2.x (no dependencies: they're already present)
    into a private folder that shadows it. Runs before anything imports `mcp`. On failure,
    the API starts without /mcp rather than not at all.
    """
    pin = Path(__file__).with_name(".space-mcp-version")
    if not pin.exists():          # local runs: the venv already has the right MCP
        return
    version = pin.read_text().strip()
    target = Path("/tmp/mcp2")
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--no-cache-dir",
                        "--target", str(target), f"mcp=={version}", f"mcp-types=={version}"], check=True, timeout=180)
        sys.path.insert(0, str(target))
        import mcp.server.mcpserver  # noqa: F401  (fails fast if the shadowing didn't work)
    except Exception as e:  # noqa: BLE001
        print(f"MCP {version} unavailable ({type(e).__name__}: {e}); starting without /mcp", flush=True)
        os.environ["DOCUMIND_DISABLE_MCP"] = "1"


_ensure_mcp2()

import spaces  # noqa: E402,I001  (must be imported before gradio)

import time  # noqa: E402

import gradio as gr  # noqa: E402
import uvicorn  # noqa: E402

from main import app as api  # noqa: E402
from services.cpu import cpu_budget, cpu_info  # noqa: E402

print(f"CPU: {cpu_info()} -> using {cpu_budget()} thread(s) for inference", flush=True)

PORT = int(os.getenv("PORT", "7860"))
WEB_APP = os.getenv("DOCUMIND_WEB_URL", "https://documind-ai-ashy-ten.vercel.app")
BOOTED = time.time()


@spaces.GPU(duration=5)
def _zerogpu_placeholder() -> str:
    """Never called: ZeroGPU only requires a decorated function wired to an event."""
    return "ok"


def status() -> str:
    """Report that the backend is up and how long it has been running."""
    mins = int((time.time() - BOOTED) // 60)
    return f"DocuMind backend is running (up {mins} min). API docs: /docs · MCP: /mcp · health: /health"


with gr.Blocks(title="DocuMind API") as demo:
    gr.Markdown(
        f"""
# DocuMind: RAG + agent backend

This Space hosts the **API** behind [DocuMind]({WEB_APP}): hybrid retrieval (BM25 + vectors, fused and
reranked), a LangGraph agent that checks its own claims, an MCP server, and a public evaluation benchmark.

- **Use the app:** [{WEB_APP.removeprefix("https://")}]({WEB_APP})
- **REST API docs:** [`/docs`](/docs) · **Benchmark data:** [`/api/eval/benchmark`](/api/eval/benchmark)
- **MCP endpoint:** `/mcp` (Streamable HTTP; see the repo README for client setup)
- **Code:** [github.com/cs-gitrp/documind-backend](https://github.com/cs-gitrp/documind-backend)
"""
    )
    check = gr.Button("Check backend status")
    out = gr.Textbox(label="Status", interactive=False)
    check.click(status, outputs=out)
    hidden = gr.Button(visible=False)
    hidden.click(_zerogpu_placeholder, outputs=out)

# FastAPI's JSON root would shadow the Gradio page at "/"; keep everything else.
api.router.routes = [r for r in api.router.routes if getattr(r, "path", None) != "/"]
# ZeroGPU may turn Gradio's server-side rendering on whatever GRADIO_SSR_MODE says. Its Node renderer then took port
# 7860 before uvicorn could bind it, and every request failed (502). Give it the next port instead. Not ssr_mode=False:
# ZeroGPU then stops the Space for having no @spaces.GPU function (seen on CardioSense, 14 Dec).
app = gr.mount_gradio_app(api, demo, path="/", node_port=PORT + 1)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT, proxy_headers=True, forwarded_allow_ips="*", timeout_keep_alive=30)
