"""Tests for the model: length formula, shapes, packing, CTC feasibility (Phase 5)."""

import pytest
import torch

from stt.data import load_full_batch
from stt.features import N_MELS
from stt.model import SpeechModel, ctc_feasibility, ctc_min_length
from stt.tokenizer import VOCAB_SIZE, encode


@pytest.fixture(scope="module")
def model() -> SpeechModel:
    torch.manual_seed(0)
    return SpeechModel().eval()


@pytest.mark.parametrize("length", [1, 2, 3, 4, 5, 300, 301, 574])
def test_output_length_formula_matches_real_convs(model, length):
    x = torch.randn(1, N_MELS, length)                # shape: [1, 80, T]
    actual = model.conv(x).shape[-1]                  # real T' from running the layers
    predicted = model.output_lengths(torch.tensor([length]))[0].item()
    assert predicted == actual
    assert predicted == -(-(-(-length // 2)) // 2)    # ceil(ceil(T / 2) / 2) for k3 s2 p1


def test_forward_shapes(model):
    lengths = torch.tensor([40, 23, 9])
    features = torch.randn(3, 40, N_MELS)             # shape: [B, T_max, 80]
    with torch.no_grad():
        logits, out_lengths = model(features, lengths)
    assert out_lengths.tolist() == [10, 6, 3]
    assert logits.shape == (3, 10, VOCAB_SIZE)        # [B, T'_max, 29]


def test_packing_makes_output_independent_of_padding(model):
    # Length 40 is divisible by 4, so no conv window at the clip's edge reaches into padding:
    # with packing, the clip's outputs must be identical alone vs. padded next to a longer clip.
    torch.manual_seed(1)
    short = torch.randn(40, N_MELS)
    long = torch.randn(100, N_MELS)
    with torch.no_grad():
        alone, _ = model(short.unsqueeze(0), torch.tensor([40]))
        padded = torch.zeros(2, 100, N_MELS)
        padded[0, :40], padded[1] = short, long
        batched, out_lengths = model(padded, torch.tensor([40, 100]))
    t = out_lengths[0].item()
    assert torch.allclose(alone[0, :t], batched[0, :t], atol=1e-5)


def test_parameter_count(model):
    n = sum(p.numel() for p in model.parameters())
    assert 2_000_000 < n < 3_500_000


def test_ctc_min_length_counts_repeats():
    assert ctc_min_length(encode("hello")) == 6       # one "ll" -> 5 + 1
    assert ctc_min_length(encode("committed")) == 11  # "mm" and "tt" -> 9 + 2
    assert ctc_min_length(encode("abc")) == 3


def test_all_clips_are_ctc_feasible(model):
    batch = load_full_batch()
    out_lengths = model.output_lengths(batch.feature_lengths)
    for t_prime, needed, ratio in ctc_feasibility(out_lengths, batch.targets, batch.target_lengths):
        assert t_prime >= needed, f"T'={t_prime} < L+R={needed}"
