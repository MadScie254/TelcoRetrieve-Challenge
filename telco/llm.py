"""Gemma 3n E4B-it answer scoring from first-token label logits.

The model input is exactly: <bos><start_of_turn>user\n{system}\n\n{user}<end_of_turn>\n<start_of_turn>model\n
which is Gemma's chat template with the system message folded into the user turn.
`input_prompt` in the submission is `{system}\n\n{user}`.
"""
from __future__ import annotations

import math

import numpy as np

TEMPLATE = "<start_of_turn>user\n{system}\n\n{user}<end_of_turn>\n<start_of_turn>model\n"


def input_prompt(system: str, user: str) -> str:
    return f"{system}\n\n{user}"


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
        text = TEMPLATE.format(system=system, user=user)
        toks = self.llm.tokenize(text.encode(), add_bos=True, special=True)
        self.llm.reset()
        self.llm.eval(toks)
        # llama-cpp-python only keeps full logits with logits_all=True; read the last row directly
        raw = np.ctypeslib.as_array(self.llm._ctx.get_logits_ith(-1), shape=(self.llm._n_vocab,))
        logits = np.array(raw, dtype=np.float64)
        logits -= logits.max()
        logz = math.log(np.exp(logits).sum())
        return {lab: float(logits[self.label_id(lab)] - logz) for lab in labels}

    def answer(self, system: str, user: str, labels: list[str]) -> tuple[str, dict[str, float]]:
        lp = self.logprobs(system, user, labels)
        return max(lp, key=lp.get), lp
