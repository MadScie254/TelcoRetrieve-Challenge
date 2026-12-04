"""Gemma 3n E4B-it answer scoring from first-token label logits.

The model input is exactly: <bos><start_of_turn>user\n{system}\n\n{user}<end_of_turn>\n<start_of_turn>model\n
which is Gemma's chat template with the system message folded into the user turn.
`input_prompt` in the submission is `{system}\n\n{user}`.
"""
from __future__ import annotations

import math

import numpy as np

TEMPLATE = "<start_of_turn>user\n{body}<end_of_turn>\n<start_of_turn>model\n"


def input_prompt(system: str, user: str) -> str:
    """The reported prompt is byte-for-byte the turn body the model is given.

    With an empty system message the two separating newlines are dropped as well, so a terse
    prompt reports exactly what was sent rather than omitting leading whitespace.
    """
    return f"{system}\n\n{user}" if system else user


def decide(lp: dict[str, float], tf_bias: float = 0.0) -> str:
    """Pick the label; for TRUE/FALSE items TRUE must beat FALSE by more than `tf_bias`.

    Measured, not chosen to taste.  The model drifts toward TRUE when the retrieved passages do not
    actually contain the line that contradicts the statement: on the validation set it answered
    TRUE wrongly 14 times against 3 wrong FALSEs, and of the items whose margin falls in (0, 8]
    79% are really FALSE -- a rate that held in all six independent retrieval configs, and the
    accuracy-vs-threshold curve is a plateau from 4 to 12 rather than a spike, so the constant is
    not fitted to one run's noise.  Multiple choice is left alone: it is already at 96% and shows
    no such asymmetry.  This rule reads only the model's own output, so the prompt reported in
    `input_prompt` and the one-call-per-question budget are both unchanged.
    """
    if tf_bias and set(lp) == {"TRUE", "FALSE"}:
        return "TRUE" if lp["TRUE"] - lp["FALSE"] > tf_bias else "FALSE"
    return max(lp, key=lp.get)


class LlamaCppScorer:
    """Dev backend (CPU, GGUF). Same prompt and same label-logit rule as the GPU backend."""

    def __init__(self, model_path: str, n_ctx: int = 4096, n_threads: int = 4):
        from llama_cpp import Llama

        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_batch=512,
            logits_all=False,
            verbose=False,
        )
        self._label_ids: dict[str, int] = {}

    def label_id(self, label: str) -> int:
        if label not in self._label_ids:
            ids = self.llm.tokenize(label.encode(), add_bos=False, special=False)
            self._label_ids[label] = ids[0]
        return self._label_ids[label]

    def logprobs(self, system: str, user: str, labels: list[str]) -> dict[str, float]:
        text = TEMPLATE.format(body=input_prompt(system, user))
        toks = self.llm.tokenize(text.encode(), add_bos=True, special=True)
        self.llm.reset()
        self.llm.eval(toks)
        # llama-cpp-python only keeps full logits with logits_all=True; read the last row directly
        raw = np.ctypeslib.as_array(self.llm._ctx.get_logits_ith(-1), shape=(self.llm._n_vocab,))
        logits = np.array(raw, dtype=np.float64)
        logits -= logits.max()
        logz = math.log(np.exp(logits).sum())
        return {lab: float(logits[self.label_id(lab)] - logz) for lab in labels}

    def answer(
        self, system: str, user: str, labels: list[str], tf_bias: float = 0.0
    ) -> tuple[str, dict[str, float]]:
        lp = self.logprobs(system, user, labels)
        return decide(lp, tf_bias), lp
