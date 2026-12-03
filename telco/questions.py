"""Question file parsing. Every question names its spec: '(according to 3GPP Rel-19, TS 29.280 v19.0.0)'."""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field

SUFFIX_RE = re.compile(
    r"\s*\(according to 3GPP Rel-(\d+),\s*TS\s+(\d+\.\d+(?:-\d+)?)\s+v(\d+\.\d+\.\d+)\)\s*$"
)


@dataclass
class Question:
    id: str
    text: str  # as given in the file, suffix included
    stem: str  # text without the '(according to ...)' suffix
    options: dict[str, str] = field(default_factory=dict)
    spec: str | None = None  # '29.280' or '38.115-1'
    release: str | None = None
    version: str | None = None

    @property
    def is_tf(self) -> bool:
        return not self.options

    @property
    def labels(self) -> list[str]:
        return ["TRUE", "FALSE"] if self.is_tf else list(self.options)


def parse_question(id_: str, text: str, options_json: str) -> Question:
    m = SUFFIX_RE.search(text)
    stem = text[: m.start()].strip() if m else text.strip()
    options = json.loads(options_json) if options_json and options_json.strip() else {}
    return Question(
        id=id_,
        text=text,
        stem=stem,
        options=options,
        spec=m.group(2) if m else None,
        release=m.group(1) if m else None,
        version=m.group(3) if m else None,
    )


def load_questions(path: str) -> list[Question]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [parse_question(r["ID"].strip(), r["question"], r["options"]) for r in csv.DictReader(f)]
