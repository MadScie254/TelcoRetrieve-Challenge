"""Thin wrapper over the OTel-Reranker-0.6B scorer shipped with the TelcoRetrieve package."""
from __future__ import annotations

from open_telco_rag.embedders.reranker import OTelReranker


class OTelScorer:
    def __init__(self, query_max_chars: int = 600, doc_max_chars: int = 2000, batch: int = 4):
        self._r = OTelReranker(
            model="farbodtavakkoli/OTel-Reranker-0.6B",
            device="auto",
            query_max_chars=query_max_chars,
            doc_max_chars=doc_max_chars,
        )
        self._r._load()
        self.batch = batch

    def score(self, query: str, docs: list[str]) -> list[float]:
        out: list[float] = []
        for i in range(0, len(docs), self.batch):
            out.extend(self._r._score_batch(query, docs[i : i + self.batch]))
        return out
