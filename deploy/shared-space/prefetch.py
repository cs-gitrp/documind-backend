"""
Put DocuMind's models into the image, so that a Space waking up reads them from its own disk. Run in DocuMind's folder.
A model that can't be loaded fails the build: better here than in front of a visitor.
"""

import sys

sys.path.insert(0, ".")

from services import embeddings, entities, intent, retrieval, speech, verifier  # noqa: E402

for name, load in {
    "search (English)": embeddings.get_model,
    "search (other languages)": embeddings.get_multilingual,
    "reranker": retrieval.get_reranker,
    "question type": intent.get_model,
    "names and dates": entities.get_model,
    "claim checker": verifier.get_model,
    "voices": speech.engine,
}.items():
    if load() is None:
        raise SystemExit(f"{name}: the model did not load")
    print(f"{name}: ready", flush=True)
