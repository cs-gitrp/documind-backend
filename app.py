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

import spaces  # noqa: I001  (must be imported before gradio)

import os
import time

import gradio as gr
import uvicorn

from main import app as api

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
app = gr.mount_gradio_app(api, demo, path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT, proxy_headers=True, forwarded_allow_ips="*", timeout_keep_alive=30)
