"""Audio loading and log-Mel feature extraction.

waveform (16 kHz) -> Mel spectrogram (25 ms window, 10 ms hop, 80 bands)
-> log -> per-utterance, per-band mean/variance normalization -> [time, 80]
"""

from pathlib import Path

import soundfile as sf
import torch
import torchaudio

SAMPLE_RATE = 16_000
N_FFT = 400        # 25 ms window
HOP_LENGTH = 160   # 10 ms hop -> 100 frames per second
N_MELS = 80
LOG_EPS = 1e-6     # avoids log(0) = -inf
NORM_EPS = 1e-5    # avoids division by zero


def load_audio(path: str | Path) -> tuple[torch.Tensor, int]:
    """Load a mono audio file with soundfile (no ffmpeg needed).

    Returns (waveform, sample_rate); waveform shape: [num_samples], float32.
    """
    audio, sr = sf.read(str(path), dtype="float32")  # shape: [num_samples]
    if sr != SAMPLE_RATE:
        raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, got {sr} Hz")
    if audio.ndim != 1:
        raise ValueError(f"{path}: expected mono audio, got shape {audio.shape}")
    return torch.from_numpy(audio), sr


class LogMelExtractor:
    """Turns a waveform into normalized log-Mel features of shape [time, n_mels]."""

    def __init__(self) -> None:
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
        )

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform shape: [num_samples]
        mel = self.mel(waveform)                          # shape: [80, T]  (T = num_samples // 160 + 1)
        log_mel = torch.log(mel + LOG_EPS)                # shape: [80, T]
        mean = log_mel.mean(dim=1, keepdim=True)          # shape: [80, 1]
        std = log_mel.std(dim=1, keepdim=True)            # shape: [80, 1]
        normalized = (log_mel - mean) / (std + NORM_EPS)  # shape: [80, T]
        return normalized.transpose(0, 1).contiguous()    # shape: [T, 80]


def extract_features(path: str | Path, extractor: LogMelExtractor | None = None) -> torch.Tensor:
    """Load a file and return its normalized log-Mel features, shape: [T, 80]."""
    extractor = extractor or LogMelExtractor()
    waveform, _ = load_audio(path)                        # shape: [num_samples]
    return extractor(waveform)                            # shape: [T, 80]
