"""Retrieval eval for notes RAG: how well does search_notes find the right note?

    uv run python -m evals.retrieval            # uses MODEL_EMBED and EMBED_DIM from .env
    uv run python -m evals.retrieval --k 5

Embeds the corpus and queries in evals/retrieval.yaml (2 requests; results are
cached in evals/results/embed_cache.json so reruns are free) and reports:
- recall@k: share of relevant notes found in the top k, averaged over queries
- MRR: mean of 1/rank of the first relevant note
- the minimum-score threshold: how many true hits it keeps and how many
  irrelevant results (incl. negative queries) it lets through, plus the
  threshold that best separates the two on this set
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from agent.llm import LLMClient
from agent.rag import DEFAULT_MIN_SCORE, to_blob

EVALS_DIR = Path(__file__).parent
DATASET = EVALS_DIR / "retrieval.yaml"
CACHE = EVALS_DIR / "results" / "embed_cache.json"


class CachingEmbedder:
    """Wraps llm.embed with a JSON file cache keyed by model, size, task and text."""

    def __init__(self, llm: LLMClient, path: Path | None = CACHE) -> None:
        self.llm = llm
        self.path = path
        self.cache: dict[str, list[float]] = {}
        if path and path.exists():
            self.cache = json.loads(path.read_text(encoding="utf-8"))
        self.requests = 0

    @staticmethod
    def _key(model: str, dim: int, task: str, text: str) -> str:
        return hashlib.sha256(f"{model}|{dim}|{task}|{text}".encode()).hexdigest()

    def embed(self, model: str, texts: list[str], task: str, dim: int) -> list[list[float]]:
        keys = [self._key(model, dim, task, t) for t in texts]
        missing = [(k, t) for k, t in zip(keys, texts, strict=True) if k not in self.cache]
        if missing:
            self.requests += 1
            vectors = self.llm.embed(model, [t for _, t in missing], task, dim)
            for (k, _), v in zip(missing, vectors, strict=True):
                self.cache[k] = v
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self.cache), encoding="utf-8")
        return [self.cache[k] for k in keys]


@dataclass
class QueryResult:
    query: str
    relevant: list[str]
    ranked: list[tuple[str, float]]  # (note id, score), best first

    def rank_of_first_relevant(self) -> int | None:
        for i, (nid, _) in enumerate(self.ranked, start=1):
            if nid in self.relevant:
                return i
        return None


def rank_all(dataset: dict, embedder, model: str, dim: int) -> list[QueryResult]:
    notes = dataset["notes"]
    doc_vecs = embedder.embed(model, [n["text"] for n in notes], "document", dim)
    query_vecs = embedder.embed(model, [q["q"] for q in dataset["queries"]], "query", dim)
    matrix = np.vstack([np.frombuffer(to_blob(v), dtype=np.float32) for v in doc_vecs])
    results = []
    for q, qv in zip(dataset["queries"], query_vecs, strict=True):
        scores = matrix @ np.frombuffer(to_blob(qv), dtype=np.float32)
        order = np.argsort(-scores)
        ranked = [(notes[i]["id"], round(float(scores[i]), 3)) for i in order]
        results.append(QueryResult(q["q"], list(q["relevant"]), ranked))
    return results


def metrics(results: list[QueryResult], k: int, min_score: float) -> dict:
    positives = [r for r in results if r.relevant]
    recall = [
        len({nid for nid, _ in r.ranked[:k]} & set(r.relevant)) / len(r.relevant) for r in positives
    ]
    ranks = [r.rank_of_first_relevant() for r in positives]
    mrr = [1 / rank if rank else 0.0 for rank in ranks]

    # threshold behaviour on the top-k results a search would return
    rel_scores, irr_scores = [], []
    for r in results:
        for nid, score in r.ranked[:k]:
            (rel_scores if nid in r.relevant else irr_scores).append(score)
    kept_rel = sum(s >= min_score for s in rel_scores)
    kept_irr = sum(s >= min_score for s in irr_scores)
    return {
        "queries": len(results),
        "positives": len(positives),
        f"recall@{k}": round(sum(recall) / len(recall), 3) if recall else None,
        "mrr": round(sum(mrr) / len(mrr), 3) if mrr else None,
        "hit@1": round(sum(1 for x in ranks if x == 1) / len(ranks), 3) if ranks else None,
        "min_score": min_score,
        "relevant_kept": f"{kept_rel}/{len(rel_scores)}",
        "irrelevant_kept": f"{kept_irr}/{len(irr_scores)}",
        "suggested_min_score": best_threshold(rel_scores, irr_scores),
    }


def best_threshold(rel: list[float], irr: list[float]) -> float | None:
    """Threshold maximizing (relevant kept) - (irrelevant kept), as a simple balance."""
    if not rel:
        return None
    candidates = sorted(set(rel + irr))
    best, best_val = None, None
    for t in candidates:
        val = sum(s >= t for s in rel) - sum(s >= t for s in irr)
        if best_val is None or val > best_val:
            best, best_val = t, val
    return round(best, 3) if best is not None else None


def load_dataset(path: Path = DATASET) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    from rich.console import Console
    from rich.table import Table

    from agent.config import ConfigError, load_settings
    from agent.llm import GeminiClient, LLMError

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    args = p.parse_args(argv)
    try:
        settings = load_settings()
        settings.require_llm()
    except ConfigError as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 1

    console = Console()
    embedder = CachingEmbedder(GeminiClient(settings.gemini_api_key, max_rpm=settings.llm_max_rpm))
    try:
        results = rank_all(load_dataset(), embedder, settings.model_embed, settings.embed_dim)
    except LLMError as e:
        console.print(f"[red]Error:[/] {e}")
        return 3
    m = metrics(results, args.k, args.min_score)

    t = Table(title=f"Per query (top {args.k})", title_justify="left")
    t.add_column("query", overflow="fold")
    t.add_column("first relevant", justify="right")
    t.add_column("top results", overflow="fold")
    for r in results:
        rank = r.rank_of_first_relevant()
        mark = "[dim]negative[/]" if not r.relevant else (f"#{rank}" if rank else "[red]miss[/]")
        if r.relevant and rank and rank > args.k:
            mark = f"[yellow]#{rank}[/]"
        top = ", ".join(
            f"[green]{nid} {sc:.2f}[/]" if nid in r.relevant else f"{nid} {sc:.2f}"
            for nid, sc in r.ranked[: args.k]
        )
        t.add_row(r.query, mark, top)
    console.print(t)
    s = Table(title=f"{settings.model_embed} @ {settings.embed_dim}", title_justify="left")
    for key in m:
        s.add_column(key, justify="right")
    s.add_row(*(str(v) for v in m.values()))
    console.print(s)
    console.print(f"[dim]{embedder.requests} embedding request(s) this run[/]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
