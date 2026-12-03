from typing import TYPE_CHECKING

from services.injection import REMINDER, Fence, fence_passages, system_message
from services.llm_router import stream_text

if TYPE_CHECKING:
    from services.conversation import Turn

PROMPT_TEMPLATES = {
    "detailed": "Answer comprehensively using only the context below. Include all relevant details.",
    "balanced": "Answer clearly and concisely using only the context below.",
    "concise": "Answer in 2-3 sentences only using the context below."
}

ANSWER_RULES = """Cite the passages you use inline with their number in square brackets, like [1] or [2][3],
placed right after the sentence they support. Only cite passage numbers that appear below.
Use Markdown (short paragraphs, bullet lists, bold for key terms) when it helps readability.
If the answer is not in the context, say: "I cannot find this information in the provided document.\""""


def build_prompt(query: str, chunks: list, response_mode: str = "detailed"):
    """Undefended single-message prompt. Kept as the baseline for the red-team eval (evals/redteam)."""
    instruction = PROMPT_TEMPLATES.get(response_mode, PROMPT_TEMPLATES["balanced"])
    # Passages are numbered in the same order as the sources list the client receives,
    # so an inline [n] maps straight to source n.
    context = "\n\n".join(
        f"[{i + 1}] (page {c.get('page', '?')}): {c['chunk']}" for i, c in enumerate(chunks)
    )
    return f"""{instruction}
{ANSWER_RULES}

Context:
{context}

Question: {query}
Answer:"""


def build_messages(
    query: str, chunks: list, response_mode: str = "balanced", fence: Fence | None = None, turn: "Turn | None" = None,
) -> tuple[list[dict], Fence]:
    """
    Injection-hardened prompt: rules in the system message, passages fenced with a
    per-request marker the document can't forge, flagged passages labelled, and a
    reminder after the data. Returns the messages and the Fence (for the output guard).
    """
    fence = fence or Fence()
    instruction = PROMPT_TEMPLATES.get(response_mode, PROMPT_TEMPLATES["balanced"])
    # Follow-ups and opinion questions get extra rules and the recent turns (services/conversation.py).
    # A plain first-turn question gets exactly the prompt the benchmark measured.
    from services.conversation import extra_rules

    extra = extra_rules(turn)
    rules = f"{ANSWER_RULES}\n{extra}" if extra else ANSWER_RULES
    user = f"""{instruction}
{rules}

Context:
{fence_passages(chunks, fence)}

{REMINDER}

Question: {query}
Answer:"""
    history = turn.history if turn else []
    return [system_message(fence), *history, {"role": "user", "content": user}], fence


def stream_response(prompt: str | list[dict], temperature: float = 0.7):
    """Stream answer tokens from the first available provider (see llm_router)."""
    messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
    yield from stream_text("answer", messages, temperature=temperature, max_tokens=2048)
