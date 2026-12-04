"""Programmatic validation items from Rel-19 chunks, each carrying its gold chunk index.

No LLM is used, so the label is exact and the gold chunk is known: retrieval recall@k is
directly measurable. Item types mirror the public test set (table lookups, definitions,
CRITICALITY settings, range bounds, numeric prose claims as TRUE/FALSE pairs).

Filters are deliberately strict. Rejected: tables of contents, boilerplate, markup and
formula fragments, and numbers that are references, clause numbers or years -- perturbing
any of those yields an item that tests nothing.
"""
from __future__ import annotations

import random
import re

# ── shared filters ───────────────────────────────────────────────────────────

BOILER = re.compile(
    r"copyright|trade ?mark|postal address|present document has been developed|"
    r"all rights reserved|reproduced except as authorized|shall not be implemented|"
    r"for the purposes of the present document|abbreviations apply|definitions apply|"
    r"following abbreviations|terms and definitions|see 3gpp tr 21\.905|"
    r"organisational partners|specifications and reports",
    re.I,
)
MARKUP = re.compile(r"[$\\{}|=<>^]|```|xmlns|https?://|\.{3,}|…|/\*|\*/")
# a number that is a reference, clause/table/figure number, version or year carries no fact
REF_CONTEXT = re.compile(
    r"(?:\[|clause|subclause|section|table|figure|annex|ts|tr|rfc|rec\.?|v|release|rel-|"
    r"step|item|note|chapter|part|annex)\s*$",
    re.I,
)
NUM_RE = re.compile(r"(?<![\w.])(\d{1,4}(?:[.,]\d+)?)(?![\w.])")
VERBISH = re.compile(
    r"\b(shall|should|is|are|was|were|may|must|can|has|have|includes?|contains?|"
    r"supports?|uses?|defines?|specifies|corresponds?|applies|equals?|consists|"
    r"provides?|indicates?|denotes?|requires?|returns?|sends?)\b",
    re.I,
)
DOTTED = re.compile(r"\.{3,}|…")
SECTION_ONLY = re.compile(r"^[A-Z]?[\d.]+[a-z]?$")


def usable_chunk(text: str) -> bool:
    return not BOILER.search(text[:400])


def _clean_cell(cell: str) -> str:
    return re.sub(r"\s+", " ", cell.replace("**", "").replace("*", "")).strip()


def _sane(cell: str, lo: int = 2, hi: int = 70) -> bool:
    return (
        lo < len(cell) < hi
        and not DOTTED.search(cell)
        and not MARKUP.search(cell)
        and not SECTION_ONLY.match(cell)
    )


def _number_carries_fact(line: str, num: str) -> bool:
    """False for references, clause numbers, versions and years."""
    pos = line.find(num)
    if pos < 0:
        return False
    if REF_CONTEXT.search(line[:pos]):
        return False
    if re.match(r"^\d{4}$", num) and 1990 <= int(num) <= 2035:
        return False
    after = line[pos + len(num) : pos + len(num) + 2]
    return not after.startswith((".", "]"))


def _distractor_numbers(value: str, pool: list[str], n: int) -> list[str]:
    try:
        v = float(value.replace(",", "."))
    except ValueError:
        return []
    out: list[str] = []
    for other in pool:
        if other != value and other not in out:
            out.append(other)
    for f in (2, 0.5, 1.5, 1.25):
        c = v * f
        s = str(int(c)) if c == int(c) else f"{c:g}"
        if s != value and s not in out:
            out.append(s)
    for d in (1, -1, 2, -2, 5, 10):
        c = v + d
        if c > 0:
            s = str(int(c)) if c == int(c) else f"{c:g}"
            if s != value and s not in out:
                out.append(s)
    return out[:n]


# ── tables ───────────────────────────────────────────────────────────────────


def _tables(text: str) -> list[tuple[list[list[str]], bool]]:
    """(rows, header_confirmed). The header is trusted only when a '|---|' rule followed
    the first row: a chunk that starts mid-table has no header, just an arbitrary row."""
    out: list[tuple[list[list[str]], bool]] = []
    cur: list[list[str]] = []
    confirmed = False
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith("|") and s.count("|") >= 2:
            if re.fullmatch(r"[|\-:\s]+", s):
                if len(cur) == 1:
                    confirmed = True
                continue
            cur.append([_clean_cell(c) for c in s.strip("|").split("|")])
        else:
            if len(cur) >= 4:
                out.append((cur, confirmed))
            cur, confirmed = [], False
    if len(cur) >= 4:
        out.append((cur, confirmed))
    return out


def table_lookup_items(spec: str, idx: int, text: str, rng: random.Random) -> list[dict]:
    """Given a row key, ask for another cell. The answer is never in the stem."""
    items = []
    for table, header_confirmed in _tables(text):
        width = min(len(r) for r in table)
        if width < 2 or any(DOTTED.search(c) for row in table for c in row):
            continue
        header, body = (table[0], table[1:]) if header_confirmed else (None, table)
        if header is not None and not all(_sane(h, 2, 40) for h in header[:width]):
            continue
        for col in range(1, width):
            keys = [r[0] for r in body]
            vals = [r[col] for r in body]
            ok = [
                i
                for i, (k, v) in enumerate(zip(keys, vals))
                if _sane(k) and _sane(v) and keys.count(k) == 1 and vals.count(v) == 1
            ]
            if len(ok) < 4:
                continue
            pick = rng.choice(ok)
            others = [vals[i] for i in ok if i != pick]
            rng.shuffle(others)
            what = header[col] if header is not None else "value"
            items.append(
                {
                    "kind": "table",
                    "spec": spec,
                    "gold": idx,
                    "stem": f'In the table, which {what} corresponds to "{keys[pick]}"?',
                    "answer_text": vals[pick],
                    "distractors": others[:4],
                }
            )
            break
    return items


# ── definitions ──────────────────────────────────────────────────────────────

DEF_RE = re.compile(r"\*\*([A-Za-z][A-Za-z0-9 _\-/()‑]{3,60}?):\*\*\s*([^\n*]{60,300})")
GENERIC_TERMS = {
    "description", "field length", "operation", "value", "name", "type", "presence",
    "range", "semantics description", "parameter", "attribute", "note", "example",
    "general", "introduction", "scope", "reference", "condition", "format", "length",
}


def definition_items(spec: str, idx: int, text: str, rng: random.Random) -> list[dict]:
    """3GPP '**Term:** definition' style only, with real terms and clause-like definitions."""
    found = [
        (t.strip(), re.sub(r"\s+", " ", d).strip().rstrip("."))
        for t, d in DEF_RE.findall(text)
    ]
    cleaned = [
        (t, d)
        for t, d in found
        if t.lower() not in GENERIC_TERMS
        and not MARKUP.search(d)
        and VERBISH.search(d)
        and 60 < len(d) < 300
    ]
    if len(cleaned) < 3:
        return []
    pick = rng.randrange(len(cleaned))
    term, definition = cleaned[pick]
    others = [d for i, (_, d) in enumerate(cleaned) if i != pick]
    rng.shuffle(others)
    return [
        {
            "kind": "definition",
            "spec": spec,
            "gold": idx,
            "stem": f"According to the specification, what does the term **{term}** describe?",
            "answer_text": definition,
            "distractors": others[:4],
        }
    ]


# ── CRITICALITY and range bounds ─────────────────────────────────────────────

CRIT_RE = re.compile(r"\{\s*ID\s+id-([A-Za-z0-9\-]+)\s+CRITICALITY\s+(ignore|reject|notify)\b")
BOUND_RE = re.compile(
    r"\|\s*(maxnoof[A-Za-z0-9]+)\s*\|\s*([^|]{10,120}?)\s*(?:Value is|is)\s*(\d{1,5})\s*\.?\s*\|"
)


def criticality_items(spec: str, idx: int, text: str) -> list[dict]:
    return [
        {
            "kind": "criticality",
            "spec": spec,
            "gold": idx,
            "stem": f"What is the CRITICALITY setting for the **{name}** element?",
            "answer_text": crit,
            "distractors": [w for w in ("ignore", "reject", "notify") if w != crit] + ["defer"],
        }
        for name, crit in CRIT_RE.findall(text)
    ]


def bound_items(spec: str, idx: int, text: str) -> list[dict]:
    items = []
    for name, desc, value in BOUND_RE.findall(text):
        d = _distractor_numbers(value, [n for n in NUM_RE.findall(text) if n != value], 3)
        if len(d) < 2:
            continue
        items.append(
            {
                "kind": "bound",
                "spec": spec,
                "gold": idx,
                "stem": f"What is the value of the range bound **{name}** ({_clean_cell(desc).rstrip('.')})?",
                "answer_text": value,
                "distractors": d,
            }
        )
    return items


# ── true/false pairs from numeric prose ──────────────────────────────────────


def _prose_lines(text: str) -> list[str]:
    out = []
    for raw in text.split("\n"):
        s = raw.strip()
        if not (60 < len(s) < 220) or s[0] not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            continue
        if not s.endswith(".") or MARKUP.search(s) or BOILER.search(s):
            continue
        if len(s.split()) < 9 or not VERBISH.search(s):
            continue
        if re.match(r"(Note|NOTE|Editor|This clause|This subclause|The present document)\b", s):
            continue
        if re.search(r"\b(expected to be|is expected|for example|e\.g\.|informative)\b", s, re.I):
            continue
        out.append(s)
    return out


def tf_items(spec: str, idx: int, text: str, rng: random.Random) -> list[dict]:
    """One TRUE (verbatim) and one FALSE (a single fact-carrying number changed)."""
    lines = _prose_lines(text)
    for line in rng.sample(lines, len(lines)):
        nums = [n for n in NUM_RE.findall(line) if _number_carries_fact(line, n)]
        if not nums:
            continue
        target = rng.choice(nums)
        repl = _distractor_numbers(target, [n for n in NUM_RE.findall(text) if n != target], 1)
        if not repl:
            continue
        false_line = re.sub(
            r"(?<![\w.])" + re.escape(target) + r"(?![\w.])", repl[0], line, count=1
        )
        if false_line == line:
            continue
        return [
            {"kind": "tf", "spec": spec, "gold": idx, "stem": line, "answer_text": "TRUE",
             "distractors": [], "evidence": line},
            {"kind": "tf", "spec": spec, "gold": idx, "stem": false_line, "answer_text": "FALSE",
             "distractors": [], "evidence": line},
        ]
    return []


# ── assembly ─────────────────────────────────────────────────────────────────


def to_question(item: dict, rng: random.Random, version: str) -> dict:
    suffix = f" (according to 3GPP Rel-19, TS {item['spec']} v{version})"
    base = {
        "spec": item["spec"],
        "gold": item["gold"],
        "kind": item["kind"],
        # the text in the chunk that makes the answer derivable; for a FALSE statement this is
        # the unperturbed line, which is what the model must see to reject the claim
        "evidence": item.get("evidence", item["answer_text"]),
    }
    if item["kind"] == "tf":
        return {"question": item["stem"] + suffix, "options": {}, "answer": item["answer_text"], **base}
    choices = [item["answer_text"], *item["distractors"]][:5]
    rng.shuffle(choices)
    options = dict(zip("ABCDE"[: len(choices)], choices))
    return {
        "question": item["stem"] + suffix,
        "options": options,
        "answer": next(k for k, v in options.items() if v == item["answer_text"]),
        **base,
    }


def items_for_chunk(spec: str, idx: int, text: str, heading: str, rng: random.Random) -> list[dict]:
    if not usable_chunk(text):
        return []
    return (
        criticality_items(spec, idx, text)
        + bound_items(spec, idx, text)
        + table_lookup_items(spec, idx, text, rng)
        + definition_items(spec, idx, text, rng)
        + tf_items(spec, idx, text, rng)
    )
