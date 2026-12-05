"""Tests for the character tokenizer (Phase 2)."""

import csv
from pathlib import Path

import pytest

from stt.tokenizer import BLANK_ID, VOCAB, VOCAB_SIZE, decode, encode

SAMPLES_CSV = Path(__file__).resolve().parents[1] / "data" / "samples" / "transcripts.csv"


def load_transcripts() -> list[str]:
    with SAMPLES_CSV.open(newline="", encoding="utf-8") as f:
        return [row["text"] for row in csv.DictReader(f)]


def test_vocab_layout():
    assert VOCAB_SIZE == 29
    assert BLANK_ID == 0
    assert VOCAB[1] == " "
    assert VOCAB[2] == "'"
    assert VOCAB[3] == "a"
    assert VOCAB[28] == "z"


def test_round_trip_all_transcripts():
    texts = load_transcripts()
    assert len(texts) == 15
    for text in texts:
        ids = encode(text)
        assert BLANK_ID not in ids  # a transcript must never contain the blank
        assert decode(ids) == text


def test_encode_lowercases():
    assert encode("HELLO") == encode("hello")


def test_unknown_character_raises():
    with pytest.raises(ValueError):
        encode("room 3")


def test_decode_rejects_bad_ids():
    with pytest.raises(ValueError):
        decode([-1])
    with pytest.raises(ValueError):
        decode([VOCAB_SIZE])
