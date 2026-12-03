"""In-spec retrieval: BM25 over the chunks of the named spec, then OTel reranker."""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from telco.questions import Question
from telco.store import Chunk, ChunkStore

STOP = set(
    "the a an of to in on for and or is are was were be by with as at from that this which what "
    "according specification shall may must can it its not no into than then there their when where "
    "who whom how many much does do did has have had been being if only any all each other".split()
)
_TOKEN = re.compile(r"[a-z0-9_]+(?:[.\-][a-z0-9_]+)*")


def tokenize(text: str) -> list[str]:
    text = text.lower().replace("‑", "-").replace("–", "-").replace("−", "-")
    out: list[str] = []
    for tok in _TOKEN.findall(text):
        parts = re.split(r"[.\-]", tok)
        if len(parts) > 1:
            out.append(tok)
        out.extend(p for p in parts if p and p not in STOP)
    return out


def query_text(q: Question) -> str:
    return " ".join([q.stem, *q.options.values()])


class SpecRetriever:
    def __init__(self, store: ChunkStore, reranker=None):
        self.store = store
        self.reranker = reranker
        self._bm25: dict[str, tuple[BM25Okapi, list[Chunk]]] = {}

    def _index(self, spec: str):
        if spec not in self._bm25:
            chunks = self.store.spec_chunks(spec)
            self._bm25[spec] = (BM25Okapi([tokenize(c.text) or ["_"] for c in chunks]), chunks)
        return self._bm25[spec]

    def candidates(self, q: Question, n: int = 12) -> list[dict]:
        """BM25 top-n chunks of the question's spec, with optional reranker scores."""
        if not q.spec:
            return []
        bm25, chunks = self._index(q.spec)
        if not chunks:
            return []
        scores = bm25.get_scores(tokenize(query_text(q)))
        order = sorted(range(len(chunks)), key=lambda i: -scores[i])[:n]
        cands = [{"idx": chunks[i].idx, "text": chunks[i].text, "bm25": float(scores[i])} for i in order]
        if self.reranker is not None and cands:
            rr_scores = self.reranker.score(q.stem + (" " + " ".join(q.options.values()) if q.options else ""), [c["text"] for c in cands])
            for c, s in zip(cands, rr_scores):
                c["rerank"] = float(s)
        return cands
