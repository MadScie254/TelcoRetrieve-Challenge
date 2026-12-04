"""Read-only access to the published Chroma index (chroma.sqlite3) to fetch all chunks of one spec.

The index stores `spec_number` ('38.115') and `filename` ('38115-1.md'); a multi-part spec such as
'38.115-1' is selected by filename. Chunk order follows the chunk index in the embedding id.
"""
from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass


@dataclass
class Chunk:
    idx: int
    text: str
    heading: str = ""


class ChunkStore:
    def __init__(self, db_dir: str):
        path = os.path.join(db_dir, "chroma.sqlite3")
        self.conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        self._cache: dict[str, list[Chunk]] = {}

    def spec_chunks(self, spec: str) -> list[Chunk]:
        if spec in self._cache:
            return self._cache[spec]
        base, _, part = spec.partition("-")
        stem = base.replace(".", "")
        file_cond = "f.string_value = ?" if part else "f.string_value like ?"
        file_arg = f"{stem}-{part}.md" if part else f"{stem}-%"
        rows = self.conn.execute(
            f"""select e.embedding_id, d.string_value, h.string_value from embeddings e
            join embedding_metadata s on s.id=e.id and s.key='spec_number'
            join embedding_metadata f on f.id=e.id and f.key='filename'
            join embedding_metadata d on d.id=e.id and d.key='chroma:document'
            left join embedding_metadata h on h.id=e.id and h.key='heading'
            where s.string_value=? and {file_cond}""",
            (base, file_arg),
        ).fetchall()
        chunks = sorted(
            (Chunk(int(i.rsplit("::", 1)[1]), t, hd or "") for i, t, hd in rows), key=lambda c: c.idx
        )
        self._cache[spec] = chunks
        return chunks
