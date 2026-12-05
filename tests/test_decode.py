"""Tests for greedy CTC decoding and CER/WER metrics (Phase 6)."""

import torch

from stt.decode import collapse_ctc, greedy_decode
from stt.metrics import cer, edit_distance, wer
from stt.tokenizer import BLANK_ID, VOCAB_SIZE, encode


def ids(pattern: str) -> list[int]:
    """'_' = blank, any other char = its token id. 'hh_e' -> [h, h, blank, e]."""
    return [BLANK_ID if ch == "_" else encode(ch)[0] for ch in pattern]


def one_hot_logits(id_rows: list[list[int]], t_max: int) -> torch.Tensor:
    logits = torch.zeros(len(id_rows), t_max, VOCAB_SIZE)  # shape: [B, T', C]
    for b, row in enumerate(id_rows):
        for t, i in enumerate(row):
            logits[b, t, i] = 10.0
    return logits


def test_collapse_keeps_blank_separated_double_letter():
    assert collapse_ctc(ids("hh_ee_l_ll_o")) == encode("hello")


def test_collapse_merges_adjacent_repeats():
    assert collapse_ctc(ids("hhheeelllooo")) == encode("helo")  # no blank -> "ll" lost


def test_collapse_all_blank_is_empty():
    assert collapse_ctc(ids("_____")) == []


def test_greedy_decode_batch_respects_lengths():
    rows = [ids("hh_i"), ids("a__bb"), ids("____")]
    logits = one_hot_logits(rows, t_max=6)
    # Steps beyond each length are filled with class 3 ('a') to prove they are ignored.
    for b, row in enumerate(rows):
        logits[b, len(row):, 3] = 20.0
    texts = greedy_decode(logits, torch.tensor([4, 5, 4]))
    assert texts == ["hi", "ab", ""]


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "abc") == 0
    assert edit_distance("a b c".split(), "a c".split()) == 1


def test_cer_and_wer():
    refs = ["hello world", "good day"]
    assert cer(refs, refs) == 0.0
    assert wer(refs, refs) == 0.0
    hyps = ["hallo world", "good"]
    assert cer(refs, hyps) == (1 + 4) / (11 + 8)  # 1 substitution; " day" deleted
    assert wer(refs, hyps) == (1 + 1) / (2 + 2)   # hello->hallo; "day" deleted
