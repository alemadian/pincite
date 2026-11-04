"""pincite: eval-gated RAG on Cohere's stack.

Retrieve (BM25 + Cohere Embed, fused), rerank (Cohere Rerank), generate
with citations or abstain (Command A+), then gate accuracy, safety, and
latency against a committed baseline. Replay fixtures make the whole
suite runnable with no network and no API key.
"""

__version__ = "0.1.0"
