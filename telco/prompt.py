"""Compact prompt builder. input_prompt = system + blank line + user message, exactly as sent to Gemma."""
from __future__ import annotations

import re

import tiktoken

from telco.questions import Question

_ENC = tiktoken.get_encoding("cl100k_base")

SYSTEM = "Answer using the 3GPP excerpts. Reply with only the answer."
MC_INSTR = "Answer with only the letter of the correct option."
TF_INSTR = "Answer with only TRUE or FALSE."
# Removing the framing entirely costs TF 15.7 points (75.7% -> 60.0%), so framing has real leverage
# on the weak kind.  TF_FRAME names the task instead of only the output format, and names both
# outcomes so it does not shift the decision toward either label: a FALSE-leaning instruction would
# re-introduce the drift the threshold analysis showed does not pay on the real test.
TF_FRAME = ("Decide whether the excerpts support or contradict the statement. "
            "Answer with only TRUE or FALSE.")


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


def terse_message(q: Question, passages: list[str], suffix: bool = True, hint: bool = False) -> tuple[str, str]:
    """Same information, ~33 fewer tokens: no system line, no '[n]' markers, no 'Question:'/
    'Options:' labels, and a bare 'Answer:' trailer that primes the label token directly.
    Returns (system, user) with an empty system."""
    ctx = "\n\n".join(passages) or "None"
    text = q.text if suffix else q.stem
    if q.is_tf:
        # TF sits 11 points below its retrieval ceiling (75.7% answered against 87.1% recall@2),
        # so on those items the evidence is usually present and the model still errs.  `hint` adds
        # one short line that points at the passages without favouring either label: a hint that
        # argued for FALSE would re-introduce the drift the threshold work showed does not pay.
        lead = "Decide from the text above.\n" if hint else ""
        return "", f"{ctx}\n\n{lead}{text}\nAnswer (TRUE/FALSE):"
    opts = "\n".join(f"{k}. {v}" for k, v in q.options.items())
    return "", f"{ctx}\n\n{text}\n{opts}\nAnswer:"


def user_message(q: Question, passages: list[str], suffix: bool = True, frame: bool = False) -> str:
    """`suffix=False` drops the '(according to 3GPP Rel-19, TS ...)' tail: the passages are
    already drawn from that spec, so it costs ~18 tokens and adds nothing."""
    ctx = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1)) or "None"
    text = q.text if suffix else q.stem
    if q.is_tf:
        tail = f"Statement: {text}\n{TF_FRAME if frame else TF_INSTR}"
    else:
        opts = "\n".join(f"{k}. {v}" for k, v in q.options.items())
        tail = f"Question: {text}\nOptions:\n{opts}\n{MC_INSTR}"
    return f"{ctx}\n\n{tail}"


def build(
    q: Question,
    passages: list[str],
    suffix: bool = True,
    terse: bool = False,
    hint: bool = False,
    frame: bool = False,
) -> tuple[str, str, str]:
    """Returns (system, user, input_prompt). input_prompt is exactly what the model is sent.

    `terse="tf"` routes the prompt FORMAT by kind: TRUE/FALSE items get the terse prompt, which
    with the hint line measured 85.7% against the full prompt's 75.7%, while multiple choice keeps
    the full prompt, which measured 96.0% against terse's 90.0%. Each kind gets the format that
    measured better for it.
    """
    if terse == "tf":
        terse = bool(q.is_tf)
    if terse:
        system, user = terse_message(q, passages, suffix, hint)
        return system, user, user
    user = user_message(q, passages, suffix, frame)
    return SYSTEM, user, f"{SYSTEM}\n\n{user}"
