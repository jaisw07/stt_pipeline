"""Acoustic model: Conv1d x2 (4x time downsampling) -> packed BiGRU -> Linear.

input [B, T, 80] -> logits [B, T', 29], with T' = output_lengths(T) (about T / 4).
"""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from stt.features import N_MELS
from stt.tokenizer import VOCAB_SIZE


class SpeechModel(nn.Module):
    def __init__(
        self,
        n_mels: int = N_MELS,
        conv_channels: int = 256,
        hidden_size: int = 256,
        num_rnn_layers: int = 2,
        num_classes: int = VOCAB_SIZE,
    ) -> None:
        super().__init__()
        # Each conv: kernel 3, stride 2, padding 1 -> halves time (ceil(T / 2)). Two of them -> 4x.
        self.conv = nn.Sequential(
            nn.Conv1d(n_mels, conv_channels, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.rnn = nn.GRU(
            input_size=conv_channels,
            hidden_size=hidden_size,
            num_layers=num_rnn_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Linear(2 * hidden_size, num_classes)  # 2x: forward + backward

    def output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """Valid time steps after the convs, derived from the conv layers themselves.

        Per Conv1d: L_out = floor((L_in + 2*padding - dilation*(kernel - 1) - 1) / stride) + 1
        """
        lengths = input_lengths.clone()  # shape: [B]
        for layer in self.conv:
            if isinstance(layer, nn.Conv1d):
                k, s = layer.kernel_size[0], layer.stride[0]
                p, d = layer.padding[0], layer.dilation[0]
                lengths = (lengths + 2 * p - d * (k - 1) - 1) // s + 1
        return lengths  # shape: [B]

    def forward(
        self, features: torch.Tensor, feature_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # features shape: [B, T, 80]; feature_lengths shape: [B] (CPU)
        x = features.transpose(1, 2)                       # shape: [B, 80, T]   (Conv1d wants channels first)
        x = self.conv(x)                                   # shape: [B, C, T']
        x = x.transpose(1, 2)                              # shape: [B, T', C]
        out_lengths = self.output_lengths(feature_lengths)  # shape: [B]

        # Packing: each clip's GRU (both directions) runs only over its own T'_i real steps.
        packed = pack_padded_sequence(x, out_lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.rnn(packed)
        x, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=x.shape[1])  # shape: [B, T', 2H]

        logits = self.classifier(x)                        # shape: [B, T', 29]
        return logits, out_lengths


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def ctc_min_length(target_ids: list[int]) -> int:
    """Fewest time steps CTC needs for this target: L + number of adjacent repeats.

    A repeated character ("ll") needs a blank between the two copies, costing one extra step.
    """
    repeats = sum(1 for a, b in zip(target_ids, target_ids[1:]) if a == b)
    return len(target_ids) + repeats


def ctc_feasibility(
    out_lengths: torch.Tensor, targets: torch.Tensor, target_lengths: torch.Tensor
) -> list[tuple[int, int, float]]:
    """Per clip: (T', L + R, ratio). Feasible iff T' >= L + R (ratio >= 1)."""
    rows = []
    for t_prime, ids in zip(out_lengths.tolist(), torch.split(targets.cpu(), target_lengths.tolist())):
        needed = ctc_min_length(ids.tolist())
        rows.append((t_prime, needed, t_prime / needed))
    return rows
