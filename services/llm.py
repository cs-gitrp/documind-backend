
from services.groq_client import client

PROMPT_TEMPLATES = {
    "detailed": "Answer comprehensively using only the context below. Include all relevant details.",
    "balanced": "Answer clearly and concisely using only the context below.",
    "concise": "Answer in 2-3 sentences only using the context below."
}

def build_prompt(query: str, chunks: list, response_mode: str = "detailed"):
    instruction = PROMPT_TEMPLATES.get(response_mode, PROMPT_TEMPLATES["balanced"])
    # Passages are numbered in the same order as the sources list the client receives,
    # so an inline [n] maps straight to source n.
    context = "\n\n".join(
        f"[{i + 1}] (page {c.get('page', '?')}): {c['chunk']}" for i, c in enumerate(chunks)
    )
    return f"""{instruction}
Cite the passages you use inline with their number in square brackets, like [1] or [2][3],
placed right after the sentence they support. Only cite passage numbers that appear below.
Use Markdown (short paragraphs, bullet lists, bold for key terms) when it helps readability.
If the answer is not in the context, say: "I cannot find this information in the provided document."

Context:
{context}

Question: {query}
Answer:"""

def stream_response(prompt: str, temperature: float = 0.7):
    stream = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        stream=True
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta