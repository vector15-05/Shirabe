from agent.llm import FakeLLM
from evals.retrieval import (
    CachingEmbedder,
    QueryResult,
    best_threshold,
    load_dataset,
    metrics,
    rank_all,
)


def test_dataset_is_consistent():
    ds = load_dataset()
    ids = [n["id"] for n in ds["notes"]]
    assert len(ids) == len(set(ids)) >= 15
    for q in ds["queries"]:
        assert set(q["relevant"]) <= set(ids), q
    assert sum(1 for q in ds["queries"] if not q["relevant"]) >= 2  # negatives present


def test_metrics_on_known_rankings():
    results = [
        QueryResult("a", ["x"], [("x", 0.9), ("y", 0.4), ("z", 0.1)]),  # hit at 1
        QueryResult("b", ["y", "z"], [("x", 0.8), ("y", 0.7), ("w", 0.3)]),  # 1 of 2, rank 2
        QueryResult("c", ["q"], [("x", 0.5), ("y", 0.4), ("z", 0.3)]),  # miss
        QueryResult("neg", [], [("x", 0.45), ("y", 0.2), ("z", 0.1)]),
    ]
    m = metrics(results, k=3, min_score=0.6)
    assert m["queries"] == 4 and m["positives"] == 3
    assert m["recall@3"] == round((1 + 0.5 + 0) / 3, 3)
    assert m["mrr"] == round((1 + 0.5 + 0) / 3, 3)
    assert m["hit@1"] == round(1 / 3, 3)
    assert m["relevant_kept"] == "2/2"  # 0.9 and 0.7 clear 0.6
    assert m["irrelevant_kept"] == "1/10"  # only x@0.8 in query b
    assert m["suggested_min_score"] == 0.7


def test_best_threshold():
    assert best_threshold([0.8, 0.7], [0.5, 0.4]) == 0.7
    assert best_threshold([], [0.5]) is None


def test_caching_embedder(tmp_path):
    fake = FakeLLM()
    path = tmp_path / "cache.json"
    e = CachingEmbedder(fake, path)
    first = e.embed("m", ["a b", "c d"], "document", 16)
    again = CachingEmbedder(fake, path).embed("m", ["c d", "a b"], "document", 16)
    assert again == [first[1], first[0]]
    assert len(fake.embed_requests) == 1  # second embedder read the file
    e.embed("m", ["a b"], "query", 16)  # different task: new request
    assert len(fake.embed_requests) == 2


def test_rank_all_with_fake_embeddings():
    ds = {
        "notes": [
            {"id": "tcs", "text": "TCS operating margin pricing"},
            {"id": "bank", "text": "bank deposit growth"},
        ],
        "queries": [{"q": "operating margin", "relevant": ["tcs"]}],
    }
    e = CachingEmbedder(FakeLLM(), None)
    (r,) = rank_all(ds, e, "m", 128)
    assert r.ranked[0][0] == "tcs" and r.rank_of_first_relevant() == 1
    assert e.requests == 2  # one for documents, one for queries
