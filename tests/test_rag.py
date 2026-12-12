import numpy as np
import pytest

from agent.llm import FakeLLM, LLMError
from agent.memory import Memory
from agent.rag import NotesIndex, to_blob
from tests.fakes import Clock


class VectorLLM:
    """Embeds by lookup in a fixed table of hand-made vectors."""

    def __init__(self, table):
        self.table = table
        self.calls = []

    def embed(self, model, texts, task, dim=None):
        self.calls.append((task, list(texts)))
        return [self.table[t] for t in texts]


@pytest.fixture
def mem():
    m = Memory(":memory:", now=Clock())
    yield m
    m.close()


def test_to_blob_normalizes():
    v = np.frombuffer(to_blob([3.0, 4.0]), dtype=np.float32)
    assert np.allclose(v, [0.6, 0.8])
    assert np.allclose(np.frombuffer(to_blob([0.0, 0.0]), dtype=np.float32), [0, 0])


def test_ranking_with_fixed_vectors(mem):
    table = {
        "margins": [1.0, 0.0, 0.0],
        "banks": [0.0, 1.0, 0.0],
        "mixed": [0.7, 0.7, 0.0],
        "query about margins": [1.0, 0.1, 0.0],
    }
    for t in ("margins", "banks", "mixed"):
        mem.add_note(t)
    llm = VectorLLM(table)
    idx = NotesIndex(mem, llm, "m", 3, min_score=0.0)
    hits = idx.search("query about margins", k=3)
    assert [h.text for h in hits] == ["margins", "mixed", "banks"]
    assert hits[0].score > hits[1].score > hits[2].score
    assert llm.calls[0][0] == "document" and llm.calls[-1] == ("query", ["query about margins"])


def test_min_score_filters_irrelevant(mem):
    mem.add_note("margins")
    mem.add_note("banks")
    llm = VectorLLM({"margins": [1, 0], "banks": [0, 1], "q": [1, 0.05]})
    hits = NotesIndex(mem, llm, "m", 2, min_score=0.5).search("q")
    assert [h.text for h in hits] == ["margins"]


def test_empty_index_makes_no_query_call(mem):
    llm = VectorLLM({})
    assert NotesIndex(mem, llm, "m", 3).search("anything") == []
    assert llm.calls == []


def test_embeds_once_and_only_new_items(mem):
    fake = FakeLLM()
    idx = NotesIndex(mem, fake, "m", 32, min_score=0.0)
    mem.add_note("TCS margins expanded in Q3")
    assert idx.index_pending() == 1
    assert idx.index_pending() == 0
    mem.add_note("HDFC deposit growth")
    idx.search("margins")
    doc_calls = [r for r in fake.embed_requests if r["task"] == "document"]
    assert [r["texts"] for r in doc_calls] == [
        ["TCS margins expanded in Q3"],
        ["HDFC deposit growth"],
    ]


def test_current_and_old_theses_are_searchable(mem):
    fake = FakeLLM()
    idx = NotesIndex(mem, fake, "m", 64, min_score=0.1)
    mem.upsert_watch("TCS.NS", "IN", "NSE", "INR", "TCS", "steady compounder in IT services")
    idx.index_pending()
    mem.upsert_watch("TCS.NS", "IN", "NSE", "INR", "TCS", "AI deals will lift revenue growth")
    hits = idx.search("AI revenue growth deals")
    assert hits[0].kind == "current_thesis" and hits[0].symbol == "TCS.NS"
    old = idx.search("steady compounder IT services")
    assert old[0].kind == "thesis" and old[0].text == "steady compounder in IT services"


def test_symbol_filter(mem):
    fake = FakeLLM()
    idx = NotesIndex(mem, fake, "m", 64, min_score=0.0)
    mem.add_note("margins improving", symbol="TCS.NS")
    mem.add_note("margins improving too", symbol="INFY.NS")
    hits = idx.search("margins", symbol="INFY.NS")
    assert [h.symbol for h in hits] == ["INFY.NS"]


def test_model_change_reembeds_everything(mem):
    fake = FakeLLM()
    mem.add_note("one")
    mem.add_note("two")
    NotesIndex(mem, fake, "old-model", 16).index_pending()
    assert NotesIndex(mem, fake, "new-model", 16).index_pending() == 2
    assert NotesIndex(mem, fake, "new-model", 32).index_pending() == 2  # size change too


def test_reindex(mem):
    fake = FakeLLM()
    idx = NotesIndex(mem, fake, "m", 16)
    mem.add_note("one")
    idx.index_pending()
    assert idx.reindex() == 1


def test_embedding_failure_leaves_items_pending(mem):
    fake = FakeLLM()
    fake.embed_error = LLMError("quota")
    idx = NotesIndex(mem, fake, "m", 16)
    mem.add_note("one")
    with pytest.raises(LLMError):
        idx.index_pending()
    fake.embed_error = None
    assert idx.index_pending() == 1


def test_fake_embedding_similarity_reflects_shared_words(mem):
    fake = FakeLLM()
    idx = NotesIndex(mem, fake, "m", 128, min_score=0.0)
    mem.add_note("Infosys deal wins and margin outlook")
    mem.add_note("Bank deposit growth slowing")
    assert idx.search("what about infosys margin")[0].text.startswith("Infosys")
