import pytest
import torch

from stt.data import Batch
from stt.model import SpeechModel
from stt.train import compute_loss, make_criterion, preflight_check, set_seed, train


def make_toy_batch(frame_lengths: list[int], texts: list[str]) -> Batch:
    from stt.tokenizer import encode

    feats = torch.zeros(len(frame_lengths), max(frame_lengths), 80)  # shape: [B, T_max, 80]
    for b, t in enumerate(frame_lengths):
        feats[b, :t] = torch.randn(t, 80)
    ids = [torch.tensor(encode(s), dtype=torch.long) for s in texts]
    return Batch(
        features=feats,
        feature_lengths=torch.tensor(frame_lengths, dtype=torch.long),
        targets=torch.cat(ids),
        target_lengths=torch.tensor([len(i) for i in ids], dtype=torch.long),
        texts=texts,
    )


def test_loss_is_finite_scalar():
    set_seed(0)
    model = SpeechModel(conv_channels=32, hidden_size=32, num_rnn_layers=1)
    batch = make_toy_batch([80, 61], ["hello", "hi"])
    loss, logits, out_lengths = compute_loss(model, batch, make_criterion())
    assert loss.dim() == 0 and torch.isfinite(loss)
    assert logits.shape == (2, 20, 29)
    assert out_lengths.tolist() == [20, 16]


def test_preflight_rejects_infeasible_clip():
    model = SpeechModel(conv_channels=32, hidden_size=32, num_rnn_layers=1)
    # 12 frames -> T' = 3 steps, but "hello" needs 5 + 1 (ll) = 6
    batch = make_toy_batch([12], ["hello"])
    with pytest.raises(ValueError):
        preflight_check(model, batch)


def test_tiny_batch_is_memorized():
    set_seed(0)
    model = SpeechModel(conv_channels=64, hidden_size=64, num_rnn_layers=1)
    batch = make_toy_batch([80, 61], ["hello", "hi"])
    history = train(model, batch, lr=3e-3, max_epochs=600, checkpoint_path=None, log=lambda s: None)
    assert history["converged"]
    assert history["predictions"] == ["hello", "hi"]
    assert history["loss"][-1] < history["loss"][0]
