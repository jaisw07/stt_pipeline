"""Character-level tokenizer for CTC (Connectionist Temporal Classification).

Index 0 is the CTC blank. This must match nn.CTCLoss(blank=0) and the greedy decoder.
"""

BLANK = "[BLANK]"
BLANK_ID = 0

# 0 = blank, 1 = space, 2 = apostrophe, 3..28 = a..z  -> 29 classes
VOCAB: list[str] = [BLANK, " ", "'"] + [chr(c) for c in range(ord("a"), ord("z") + 1)]

CHAR_TO_ID: dict[str, int] = {ch: i for i, ch in enumerate(VOCAB)}

VOCAB_SIZE: int = len(VOCAB)  # 29


def encode(text: str) -> list[int]:
    """Turn a transcript into token ids. Raises ValueError on any unknown character."""
    ids: list[int] = []
    for ch in text.lower():
        if ch not in CHAR_TO_ID:
            raise ValueError(f"Character {ch!r} is not in the vocabulary (text: {text!r})")
        ids.append(CHAR_TO_ID[ch])
    return ids


def decode(ids: list[int]) -> str:
    """Turn token ids back into text with a plain lookup.

    No CTC collapsing happens here (that is decode.py's job, Phase 6).
    """
    chars: list[str] = []
    for i in ids:
        if not 0 <= i < VOCAB_SIZE:
            raise ValueError(f"Token id {i} is out of range 0..{VOCAB_SIZE - 1}")
        chars.append(VOCAB[i])
    return "".join(chars)
