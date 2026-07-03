"""Pipeline configuration.

Defaults are plain frozen dataclasses so a config is hashable context for
a run and cannot drift mid-pipeline. Model names follow the pinned corpus
snapshot under corpus/ (see docs-models); change them here, then re-record
fixtures, since fixture keys hash the full request payload.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelConfig:
    # current generation, each verified with a live probe on 2026-07-03:
    # command-a-plus-05-2026 (docs-command-a-plus), embed-v4.0 at a pinned
    # 1024 output dimension (docs-cohere-embed), rerank-v4.0-pro
    # (docs-rerank). Changing any of these requires a fixture re-record,
    # since fixture keys hash the full request payload.
    chat: str = "command-a-plus-05-2026"
    embed: str = "embed-v4.0"
    # required for Matryoshka models like embed-v4.0; None lets the model
    # use its native dimensionality (1536 for embed-v4.0, 1024 for
    # embed-english-v3.0)
    embed_output_dimension: int | None = 1024
    rerank: str = "rerank-v4.0-pro"
    # the docs snapshot's examples show "accurate", but the live API 400s
    # on it for current chat models ("This model does not support the
    # provided citation mode: accurate"); "fast" is accepted and returns
    # structured citations. None omits the option entirely.
    citation_mode: str | None = "fast"


@dataclass(frozen=True)
class RetrievalConfig:
    # candidates pulled from each retriever before fusion
    bm25_top_k: int = 20
    dense_top_k: int = 20
    # reciprocal rank fusion constant (standard default from the RRF paper)
    rrf_k: int = 60
    # fused candidates sent to Cohere Rerank, and how many survive it
    rerank_pool: int = 20
    rerank_top_n: int = 5
    # below this top rerank relevance score the pipeline abstains without
    # calling the chat model; initial value, tune against the live baseline
    abstain_threshold: float = 0.2
    # approximate-token budget per chunk: citation precision first; also v3-portable
    # for Cohere embeddings with headroom for the approximation error
    max_chunk_tokens: int = 480


@dataclass(frozen=True)
class PipelineConfig:
    models: ModelConfig = field(default_factory=ModelConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
