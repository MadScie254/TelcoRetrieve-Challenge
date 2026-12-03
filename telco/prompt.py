"""Compact prompt builder. input_prompt = system + blank line + user message, exactly as sent to Gemma."""
from __future__ import annotations

import re

import tiktoken

from telco.questions import Question

_ENC = tiktoken.get_encoding("cl100k_base")

SYSTEM = "Answer using the 3GPP excerpts. Reply with only the answer."
MC_INSTR = "Answer with only the letter of the correct option."
TF_INSTR = "Answer with only TRUE or FALSE."


def count_tokens(text: str) -> int:
    return len(_ENC.encode(text, disallowed_special=()))


def clean_chunk(text: str) -> str:
    """Drop markdown noise that costs tokens but carries no content."""
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s or re.fullmatch(r"[|\-:\s]+", s):  # blank or table rule lines
            continue
        if s.startswith("|") and s.endswith("|"):  # table row -> 'a | b | c'
            s = " | ".join(c.strip() for c in s.strip("|").split("|"))
        lines.append(s)
    return "\n".join(lines)


def trim_to_budget(text: str, query_tokens: set[str], cap: int) -> str:
    """Keep the lines that overlap the query most until `cap` tokens, in original order."""
    from telco.retrieve import tokenize

    if count_tokens(text) <= cap:
        return text
    lines = text.split("\n")
    scored = sorted(
        range(len(lines)),
        key=lambda i: -len(query_tokens & set(tokenize(lines[i]))) / (1 + 0.002 * len(lines[i])),
    )
    keep: set[int] = set()
    used = 0
    for i in scored:
        n = count_tokens(lines[i]) + 1
        if used + n > cap:
            continue
        keep.add(i)
        used += n
    return "\n".join(lines[i] for i in sorted(keep))


def user_message(q: Question, passages: list[str]) -> str:
    ctx = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1)) or "None"
    if q.is_tf:
        tail = f"Statement: {q.text}\n{TF_INSTR}"
    else:
        opts = "\n".join(f"{k}. {v}" for k, v in q.options.items())
        tail = f"Question: {q.text}\nOptions:\n{opts}\n{MC_INSTR}"
    return f"{ctx}\n\n{tail}"


def build(q: Question, passages: list[str]) -> tuple[str, str, str]:
    """Returns (system, user, input_prompt)."""
    user = user_message(q, passages)
    return SYSTEM, user, f"{SYSTEM}\n\n{user}"
