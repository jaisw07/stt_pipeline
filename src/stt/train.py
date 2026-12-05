"""Full-batch CTC training loop for the overfit test.

forward -> log_softmax -> [T', B, C] -> CTCLoss -> backward -> clip grads -> Adam step.
Stops when every clip greedy-decodes exactly to its transcript AND loss < target_loss.

Run from the command line:  uv run python -m stt.train
"""

import random
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from stt.data import Batch, load_full_batch
from stt.decode import greedy_decode
from stt.model import SpeechModel, count_parameters, ctc_feasibility
from stt.tokenizer import BLANK_ID

# src/stt/train.py -> parents[2] is the repo root
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / "checkpoints" / "overfit.pt"


def set_seed(seed: int = 0) -> None:
    """Seed every random source we use (Python, NumPy, PyTorch CPU + GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """GPU if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_criterion() -> nn.CTCLoss:
    # blank=0 matches the tokenizer and decoder.
    # reduction="mean": each clip's loss / its target length, then averaged over the batch.
    # zero_infinity=False: an impossible alignment must show up as inf, not be silently hidden.
    return nn.CTCLoss(blank=BLANK_ID, reduction="mean", zero_infinity=False)


def compute_loss(
    model: SpeechModel, batch: Batch, criterion: nn.CTCLoss
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One forward pass + CTC loss. Returns (loss, logits, out_lengths)."""
    logits, out_lengths = model(batch.features, batch.feature_lengths)  # shape: [B, T', C], [B]
    log_probs = F.log_softmax(logits, dim=-1)                           # shape: [B, T', C]  (log-probs over classes)
    log_probs = log_probs.transpose(0, 1)                               # shape: [T', B, C]  (CTCLoss wants time first)
    loss = criterion(
        log_probs,            # shape: [T', B, C]
        batch.targets,        # shape: [sum(L)], flattened transcripts
        out_lengths,          # shape: [B], DOWNSAMPLED lengths (valid steps per clip)
        batch.target_lengths, # shape: [B], characters per transcript
    )                         # shape: [] (scalar)
    return loss, logits, out_lengths


def preflight_check(model: SpeechModel, batch: Batch) -> list[tuple[int, int, float]]:
    """Before training: every clip must satisfy T' >= L + repeats, else CTC loss would be inf."""
    out_lengths = model.output_lengths(batch.feature_lengths)  # shape: [B]
    rows = ctc_feasibility(out_lengths, batch.targets, batch.target_lengths)
    bad = [i for i, (t_prime, needed, _) in enumerate(rows) if t_prime < needed]
    if bad:
        raise ValueError(f"CTC infeasible for clips {bad}: (T', L+R) = {[rows[i][:2] for i in bad]}")
    return rows


@torch.no_grad()
def predict(model: SpeechModel, batch: Batch) -> list[str]:
    """Greedy-decode the batch in eval mode."""
    was_training = model.training
    model.eval()
    logits, out_lengths = model(batch.features, batch.feature_lengths)  # shape: [B, T', C], [B]
    texts = greedy_decode(logits, out_lengths)
    model.train(was_training)
    return texts


def train(
    model: SpeechModel,
    batch: Batch,
    *,
    lr: float = 1e-3,
    max_epochs: int = 3000,
    target_loss: float = 0.05,
    grad_clip: float = 1.0,
    log_every: int = 25,
    snapshot_every: int = 250,
    snapshot_clips: int = 3,
    checkpoint_path: str | Path | None = DEFAULT_CHECKPOINT,
    log: Callable[[str], None] = print,
) -> dict:
    """Train on one full batch (1 epoch = 1 step) until it is memorized.

    `batch` must already be on the model's device. Returns a history dict.
    """
    preflight_check(model, batch)
    criterion = make_criterion()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history: dict = {"loss": [], "converged": False, "epochs": 0, "predictions": []}

    model.train()
    start = time.time()
    for epoch in range(1, max_epochs + 1):
        optimizer.zero_grad()
        loss, _, _ = compute_loss(model, batch, criterion)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Loss became {loss.item()} at epoch {epoch}")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)  # tame early CTC gradient spikes
        optimizer.step()

        loss_value = loss.item()
        history["loss"].append(loss_value)

        if epoch % log_every == 0 or epoch == 1:
            log(f"epoch {epoch:5d} | loss {loss_value:.4f} | {time.time() - start:6.1f}s")

        if epoch % snapshot_every == 0:
            preds = predict(model, batch)
            for ref, hyp in list(zip(batch.texts, preds))[:snapshot_clips]:
                log(f"    ref: {ref}\n    hyp: {hyp}")

        # Stopping rule: cheap loss check first, decode only once loss is low.
        if loss_value < target_loss:
            preds = predict(model, batch)
            if preds == batch.texts:
                history["converged"] = True
                log(f"epoch {epoch:5d} | loss {loss_value:.4f} | all {len(preds)} clips exact -> stop")
                break

    history["epochs"] = epoch
    history["predictions"] = predict(model, batch)
    if not history["converged"]:
        log(f"stopped at max_epochs={max_epochs} without exact match on every clip")

    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "epochs": epoch, "loss": history["loss"]}, checkpoint_path)
        repo_root = DEFAULT_CHECKPOINT.parents[1]
        shown = checkpoint_path.relative_to(repo_root) if checkpoint_path.is_relative_to(repo_root) else checkpoint_path
        log(f"checkpoint saved to {shown.as_posix()}")  # repo-relative: no local paths in logs
    return history


def main() -> None:
    set_seed(0)
    device = get_device()
    batch = load_full_batch().to(device)
    model = SpeechModel().to(device)
    print(f"device: {device} | parameters: {count_parameters(model):,}")
    print(f"features {tuple(batch.features.shape)} | targets {tuple(batch.targets.shape)}")

    for i, (t_prime, needed, ratio) in enumerate(preflight_check(model, batch)):
        print(f"clip {i:2d}: T'={t_prime:3d}  L+R={needed:3d}  ratio={ratio:.2f}")

    history = train(model, batch)
    exact = sum(r == h for r, h in zip(batch.texts, history["predictions"]))
    print(f"\nconverged: {history['converged']} | epochs: {history['epochs']} | "
          f"final loss: {history['loss'][-1]:.4f} | exact: {exact}/{len(batch.texts)}")


if __name__ == "__main__":
    main()
