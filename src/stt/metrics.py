"""Edit distance (Levenshtein), CER and WER, written by hand."""

from collections.abc import Sequence


def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    """Fewest insertions, deletions and substitutions turning `ref` into `hyp`.

    Dynamic programming, keeping only one row: prev[j] = distance(ref[:i-1], hyp[:j]).
    """
    prev = list(range(len(hyp) + 1))  # distance from "" to hyp[:j] = j insertions
    for i in range(1, len(ref) + 1):
        curr = [i] + [0] * len(hyp)   # distance from ref[:i] to "" = i deletions
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,          # delete ref[i-1]
                curr[j - 1] + 1,      # insert hyp[j-1]
                prev[j - 1] + cost,   # substitute (or match, cost 0)
            )
        prev = curr
    return prev[-1]


def cer(refs: list[str], hyps: list[str]) -> float:
    """Character Error Rate: total character edits / total reference characters."""
    errors = sum(edit_distance(r, h) for r, h in zip(refs, hyps, strict=True))
    return errors / sum(len(r) for r in refs)


def wer(refs: list[str], hyps: list[str]) -> float:
    """Word Error Rate: total word edits / total reference words."""
    errors = sum(edit_distance(r.split(), h.split()) for r, h in zip(refs, hyps, strict=True))
    return errors / sum(len(r.split()) for r in refs)
