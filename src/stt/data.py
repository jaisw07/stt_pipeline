"""Dataset of the sample clips and the padding collate function.

Each item: (features [T, 80], target ids [L], text).
A batch: padded features [B, T_max, 80] + true frame lengths, flattened targets + target lengths.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from stt.features import LogMelExtractor, extract_features
from stt.tokenizer import encode

# src/stt/data.py -> parents[2] is the repo root
DEFAULT_SAMPLES_DIR = Path(__file__).resolve().parents[2] / "data" / "samples"


class SpeechDataset(Dataset):
    """Reads transcripts.csv and returns (features, target ids, text) per clip."""

    def __init__(self, samples_dir: str | Path = DEFAULT_SAMPLES_DIR) -> None:
        self.samples_dir = Path(samples_dir)
        with (self.samples_dir / "transcripts.csv").open(newline="", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.extractor = LogMelExtractor()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        row = self.rows[idx]
        # Normalized per clip here, i.e. BEFORE any padding happens.
        features = extract_features(self.samples_dir / row["file"], self.extractor)  # shape: [T, 80]
        targets = torch.tensor(encode(row["text"]), dtype=torch.long)               # shape: [L]
        return features, targets, row["text"]


@dataclass
class Batch:
    features: torch.Tensor         # shape: [B, T_max, 80], zero-padded
    feature_lengths: torch.Tensor  # shape: [B], true frame counts (long, CPU)
    targets: torch.Tensor          # shape: [sum(L)], all transcripts concatenated (long)
    target_lengths: torch.Tensor   # shape: [B], characters per transcript (long, CPU)
    texts: list[str]               # ground-truth strings, for display

    def to(self, device: torch.device | str) -> "Batch":
        """Move the big tensors to `device`. Lengths stay on CPU (packing needs CPU lengths)."""
        return Batch(
            features=self.features.to(device),
            feature_lengths=self.feature_lengths,
            targets=self.targets.to(device),
            target_lengths=self.target_lengths,
            texts=self.texts,
        )


def collate_fn(items: list[tuple[torch.Tensor, torch.Tensor, str]]) -> Batch:
    """Pad features to the longest clip, record true lengths, flatten targets."""
    features_list, targets_list, texts = zip(*items)

    feature_lengths = torch.tensor([f.shape[0] for f in features_list], dtype=torch.long)  # shape: [B]
    features = pad_sequence(list(features_list), batch_first=True, padding_value=0.0)    # shape: [B, T_max, 80]

    target_lengths = torch.tensor([t.shape[0] for t in targets_list], dtype=torch.long)    # shape: [B]
    targets = torch.cat(targets_list)                                                      # shape: [sum(L)]

    return Batch(features, feature_lengths, targets, target_lengths, list(texts))


def load_full_batch(samples_dir: str | Path = DEFAULT_SAMPLES_DIR) -> Batch:
    """All clips as one batch (we train full-batch: 1 epoch = 1 step)."""
    dataset = SpeechDataset(samples_dir)
    return collate_fn([dataset[i] for i in range(len(dataset))])
