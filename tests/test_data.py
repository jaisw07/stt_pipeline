"""Tests for the dataset and the padding collate function (Phase 4)."""

import soundfile as sf
import torch

from stt.data import DEFAULT_SAMPLES_DIR, SpeechDataset, collate_fn, load_full_batch
from stt.features import HOP_LENGTH, N_MELS
from stt.tokenizer import BLANK_ID, encode


def make_item(num_frames: int, text: str) -> tuple[torch.Tensor, torch.Tensor, str]:
    features = torch.randn(num_frames, N_MELS) + 5.0  # +5 so no real value is exactly 0
    return features, torch.tensor(encode(text), dtype=torch.long), text


def test_collate_pads_and_records_lengths():
    items = [make_item(7, "hi"), make_item(3, "hello"), make_item(5, "a b")]
    batch = collate_fn(items)

    assert batch.features.shape == (3, 7, N_MELS)  # rectangular: [B, T_max, 80]
    assert batch.feature_lengths.tolist() == [7, 3, 5]
    assert batch.feature_lengths.dtype == torch.long

    for i, (features, _, _) in enumerate(items):
        n = features.shape[0]
        assert torch.equal(batch.features[i, :n], features)  # real frames unchanged
        assert torch.all(batch.features[i, n:] == 0)         # pad region is zeros


def test_collate_flattens_targets():
    items = [make_item(7, "hi"), make_item(3, "hello"), make_item(5, "a b")]
    batch = collate_fn(items)

    assert batch.target_lengths.tolist() == [2, 5, 3]
    assert batch.targets.dim() == 1
    assert batch.targets.tolist() == encode("hi") + encode("hello") + encode("a b")
    assert batch.targets.dtype == torch.long
    assert int(batch.target_lengths.sum()) == batch.targets.numel()
    assert batch.texts == ["hi", "hello", "a b"]


def test_real_dataset_lengths():
    dataset = SpeechDataset()
    assert len(dataset) == 15
    batch = load_full_batch()

    assert batch.features.shape == (15, int(batch.feature_lengths.max()), N_MELS)
    for i, row in enumerate(dataset.rows):
        num_samples = sf.info(DEFAULT_SAMPLES_DIR / row["file"]).frames
        assert batch.feature_lengths[i] == num_samples // HOP_LENGTH + 1
        assert batch.target_lengths[i] == len(row["text"])
    assert BLANK_ID not in batch.targets.tolist()
