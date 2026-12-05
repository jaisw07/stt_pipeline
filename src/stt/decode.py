"""Greedy CTC decoding: argmax per step -> collapse repeats -> remove blanks -> text."""

import torch

from stt.tokenizer import BLANK_ID, decode


def collapse_ctc(ids: list[int], blank_id: int = BLANK_ID) -> list[int]:
    """Merge runs of the same id, then drop blanks.

    [h, h, blank, e, l, l, blank, l, o] -> [h, e, l, l, o]
    (the blank between the two l-runs is what keeps the double letter).
    """
    out: list[int] = []
    prev = None
    for i in ids:
        if i != prev and i != blank_id:
            out.append(i)
        prev = i
    return out


def greedy_decode(logits: torch.Tensor, out_lengths: torch.Tensor) -> list[str]:
    """Decode a batch. Only the first out_lengths[b] steps of clip b are used (the rest is padding)."""
    # logits shape: [B, T', C]; out_lengths shape: [B]
    best = logits.argmax(dim=-1).cpu()  # shape: [B, T']  (most likely class per step)
    texts: list[str] = []
    for b, length in enumerate(out_lengths.tolist()):
        ids = best[b, :length].tolist()  # shape: [T'_b], valid steps only
        texts.append(decode(collapse_ctc(ids)))
    return texts
